"""Causal YOLO/ByteTrack velocities for the existing vector-field pipeline.

Images and optional road geometry are the only detector inputs. Event times,
event boxes and accident labels are deliberately absent from this API.
Numeric zeros outside ``support`` are storage placeholders, never observations
of a stopped vehicle. Downstream idle rules must respect ``clean.support``.
"""
from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from flow_filters import CleanFlow
from vehicle_tracker import VehicleTracker

VELOCITY_TRACK_FIELDS = (
    "frame", "time_s", "track_id", "class", "confidence", "source", "part",
    "x1_source_px", "y1_source_px", "x2_source_px", "y2_source_px",
    "vx_px_s", "vy_px_s", "speed_px_s", "velocity_valid", "velocity_samples",
    "fresh_observation", "observation_age_s", "support_area_px", "support_kind",
)


@dataclass
class VelocityFrame:
    clean: CleanFlow
    support: np.ndarray
    observation_support: np.ndarray
    occupancy: np.ndarray
    observed: bool
    vehicles: list
    track_rows: list[dict]
    object_speeds_px_s: list[float]
    mean_speed_px_s: float
    median_speed_px_s: float
    part_speeds_px_s: dict[int, float]
    time_s: float

    @property
    def flow(self):
        return self.clean.flow

    @property
    def velocity_px_s(self):
        """Processing-image px/s, NaN outside velocity support."""
        return self.clean.velocity_px_s


@dataclass
class _History:
    points: deque = field(default_factory=lambda: deque(maxlen=64))
    velocity: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))


class YoloVelocitySource:
    """Load CPU models once; reset track histories, retaining models, on cuts.

    ``fps`` is the nominal source/CFR rate expected by existing DivCurl and
    speed meters. A measured displacement/dt is divided by this rate to produce
    their processing px/frame input. The actual observation dt, not inference
    frequency or frame number, determines measured speed. ``scale`` maps
    original pixels to processing pixels (scalar, or (scale_x, scale_y)).

    Between observations, the most recent measured velocity translates the
    object support causally for at most max_age_s. There is no interpolation
    across the road or use of future observations. A fresh detector miss
    immediately removes that object's support.
    """

    def __init__(self, fps, scale=1.0, custom_model=None, seg_model=None, hz=4.0,
                 imgsz=640, conf=0.15, config_dir=None, tracker=None,
                 velocity_window_s=1.0, min_velocity_dt_s=0.05,
                 max_gap_s=None, max_age_s=None, moving_threshold_px_s=1.5):
        self.fps, self.hz = float(fps), float(hz)
        self.scale = np.broadcast_to(np.asarray(scale, dtype=float), (2,)).copy()
        self.velocity_window_s = float(velocity_window_s)
        self.min_velocity_dt_s = float(min_velocity_dt_s)
        self.max_gap_s = max(0.75, 2.0 / self.hz) if max_gap_s is None and self.hz > 0 else float(max_gap_s or 0)
        self.max_age_s = min(0.4, 1.6 / self.hz) if max_age_s is None and self.hz > 0 else float(max_age_s or 0)
        self.moving_threshold_px_s = float(moving_threshold_px_s)
        numeric = (self.fps, self.hz, self.velocity_window_s, self.min_velocity_dt_s, self.max_gap_s, self.max_age_s, self.moving_threshold_px_s)
        if (not all(math.isfinite(v) for v in numeric) or min(self.fps, self.hz, self.velocity_window_s, self.min_velocity_dt_s, self.max_gap_s) <= 0
                or self.max_age_s < 0 or self.max_age_s > 0.4 or self.moving_threshold_px_s < 0
                or not np.isfinite(self.scale).all() or (self.scale <= 0).any()):
            raise ValueError("Invalid fps, resize scale, inference rate, velocity window or causal TTL")
        if tracker is None:
            root = Path(__file__).resolve().parent.parent
            custom_model = root / "Training Results/weights/best.pt" if custom_model is None else custom_model
            seg_model = root / "models/yolo11n-seg.pt" if seg_model is None else seg_model
            # VehicleTracker checks local paths before YOLO construction and
            # explicitly uses device='cpu'. No implicit weight downloads.
            tracker = VehicleTracker(custom_model or None, seg_model or None,
                                     hz=self.hz, imgsz=imgsz, conf=conf, config_dir=config_dir)
        self.tracker = tracker
        self.histories = {}
        self._last_t = None
        self._last_result = None
        self._metadata = None

    def reset(self):
        self.tracker.reset()
        self.histories.clear()
        self._last_t = None
        self._last_result = None

    def metadata(self):
        if self._metadata is None:
            base = self.tracker.metadata() if hasattr(self.tracker, "metadata") else {"tracker": "injected"}
            self._metadata = {
                **base, "velocity_source": "yolo_tracks", "device": "cpu", "fps": self.fps,
                "processing_scale_xy": self.scale.tolist(), "inference_hz": self.hz,
                "velocity_estimator": "causal same-ID center least-squares slope in actual seconds",
                "velocity_window_s": self.velocity_window_s, "minimum_velocity_dt_s": self.min_velocity_dt_s,
                "maximum_observation_gap_s": self.max_gap_s, "causal_support_max_age_s": self.max_age_s,
                "moving_threshold_source_px_s": self.moving_threshold_px_s,
                "field_units": "processing image px/nominal source frame",
                "object_speed_units": "original image px/s; not physical km/h",
                "support_policy": "segmentation mask, otherwise explicit bounding-box fallback; clipped to road",
                "overlap_policy": "segmentation before box, then confidence; never average opposing vectors",
                "road_w_is_observability": False, "missing_velocity_is_zero": False,
                "zero_speed_is_valid_when_supported": True, "warmup_is_unknown": True,
                "manual_event_time_used_for_detection": False, "manual_event_bbox_used_for_detection": False,
                "manual_road_geometry_allowed": True, "global_road_interpolation": False,
                "model_lifetime": "one loaded tracker per adapter; models retained across scene resets",
                "limitations": ["Static-camera image velocities; no camera-motion compensation or metric calibration.",
                                "ID switches, detection jitter and misses affect velocity; first/new/lost tracks are unknown.",
                                "Bounding-box fallback includes background and is not an exact vehicle silhouette.",
                                "Held support is causal extrapolation, not a fresh detector measurement."]}
        return copy.deepcopy(self._metadata)

    def _observe(self, vehicles, t):
        for vehicle in vehicles:
            if not math.isfinite(float(vehicle.time)) or abs(float(vehicle.time) - t) > 1e-5:
                raise ValueError("Fresh track observation must use the current source timestamp")
            box = np.asarray(vehicle.box, dtype=float)
            if box.shape != (4,) or not np.isfinite(box).all() or (box[2:] <= box[:2]).any():
                continue
            history = self.histories.setdefault(int(vehicle.id), _History())
            if history.points and t - history.points[-1][0] > self.max_gap_s:
                history.points.clear()
                history.velocity[:] = np.nan
            point = (box[:2] + box[2:]) / 2
            if history.points and abs(t - history.points[-1][0]) <= 1e-8:
                history.points[-1] = (t, point)
            else:
                history.points.append((t, point))
            while len(history.points) > 2 and t - history.points[0][0] > self.velocity_window_s:
                history.points.popleft()
            if len(history.points) < 2 or t - history.points[0][0] < self.min_velocity_dt_s:
                history.velocity[:] = np.nan
                continue
            times = np.asarray([p[0] for p in history.points], dtype=float)
            points = np.stack([p[1] for p in history.points])
            centered = times - times.mean()
            history.velocity = (centered[:, None] * (points - points.mean(axis=0))).sum(axis=0) / float((centered ** 2).sum())
        # Bound memory for long videos with many successive ByteTrack IDs.
        self.histories = {ident: h for ident, h in self.histories.items() if h.points and t - h.points[-1][0] <= self.max_gap_s}

    @staticmethod
    def _support(vehicle, shape):
        mask = getattr(vehicle, "mask", None)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != shape:
                raise ValueError("Tracker mask must use processing-frame coordinates")
            if mask.any():
                return mask.copy(), "segmentation"
        mask = np.zeros(shape, bool)
        x1, y1 = np.floor(vehicle.box[:2]).astype(int)
        x2, y2 = np.ceil(vehicle.box[2:]).astype(int)
        x1, x2 = np.clip((x1, x2), 0, shape[1])
        y1, y2 = np.clip((y1, y2), 0, shape[0])
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True
        return mask, "bbox_fallback"

    def update(self, frame, t, road_mask=None, inference_frame=None, cut=False,
               valid=True, labels=None, frame_index=None):
        t = float(t)
        if not math.isfinite(t) or t < 0:
            raise ValueError("Source timestamp must be finite and nonnegative; t=0 is valid")
        if cut:
            self.reset()
        if self._last_t is not None and t < self._last_t - 1e-8:
            raise ValueError("Source time went backwards without a scene reset")
        self._last_t = t
        shape = tuple(frame.shape[:2])
        road = np.ones(shape, bool) if road_mask is None else np.asarray(road_mask, dtype=bool)
        if road.shape != shape or (labels is not None and np.asarray(labels).shape != shape):
            raise ValueError("Road mask/labels must match processing-frame shape")
        tracking_frame, tracking_labels = frame, labels
        tracking_shape = shape
        if inference_frame is not None:
            resized_size = (round(inference_frame.shape[1] * self.scale[0]), round(inference_frame.shape[0] * self.scale[1]))
            if resized_size != (shape[1], shape[0]):
                # Main flow drops an odd final row/column for its video writer.
                # YOLO coordinates first map to the complete resize, then crop;
                # mapping directly to the cropped size would shrink velocities.
                if resized_size[0] - shape[1] not in (0, 1) or resized_size[1] - shape[0] not in (0, 1):
                    raise ValueError("Scale/inference-frame dimensions differ by more than the supported odd-edge crop")
                tracking_frame = cv2.resize(inference_frame, resized_size, interpolation=cv2.INTER_AREA)
                tracking_shape = tuple(tracking_frame.shape[:2])
                if labels is not None:
                    tracking_labels = np.full(tracking_shape, -1, dtype=np.asarray(labels).dtype)
                    tracking_labels[:shape[0], :shape[1]] = labels
        if valid:
            vehicles, observed = self.tracker.update(tracking_frame, t, labels=tracking_labels, inference_frame=inference_frame)
            vehicles = list(vehicles)
            if observed:
                self._observe(vehicles, t)
        else:
            # Unknown image quality cannot carry a stop/velocity history.
            self.histories.clear()
            vehicles, observed = [], False
        support = np.zeros(shape, bool)
        occupancy = np.zeros(shape, bool)
        velocity = np.full((*shape, 2), np.nan, np.float32)
        output_vehicles, prepared, rows = [], [], []
        speeds, speeds_by_part = [], {}
        for original in vehicles:
            box = np.asarray(original.box, dtype=float)
            if box.shape != (4,) or not np.isfinite(box).all() or (box[2:] <= box[:2]).any():
                self.histories.pop(int(original.id), None)
                continue
            if not math.isfinite(float(original.time)):
                raise ValueError("Track timestamp must be finite")
            age = t - float(original.time)
            if age < -1e-6:
                raise ValueError("Future track observation supplied to a causal adapter")
            if age > self.max_age_s + 1e-8:
                continue
            vehicle = copy.copy(original)
            vehicle.box = np.asarray(original.box, dtype=np.float32).copy()
            history = self.histories.get(int(vehicle.id))
            measured = history is not None and np.isfinite(history.velocity).all()
            estimated = history.velocity if measured else np.full(2, np.nan)
            if age > 1e-8 and measured:
                shift = estimated * age
                vehicle.box += np.tile(shift, 2)
                if vehicle.mask is not None:
                    matrix = np.array([[1, 0, shift[0]], [0, 1, shift[1]]], np.float32)
                    vehicle.mask = cv2.warpAffine(np.asarray(vehicle.mask, np.uint8), matrix, (shape[1], shape[0]), flags=cv2.INTER_NEAREST) > 0
            elif vehicle.mask is not None and np.asarray(vehicle.mask).shape == tracking_shape:
                vehicle.mask = np.asarray(vehicle.mask)[:shape[0], :shape[1]].copy()
            vehicle.box[[0, 2]] = np.clip(vehicle.box[[0, 2]], 0, shape[1])
            vehicle.box[[1, 3]] = np.clip(vehicle.box[[1, 3]], 0, shape[0])
            if (vehicle.box[2:] <= vehicle.box[:2]).any():
                continue
            if labels is not None:
                vehicle.part = VehicleTracker.assign_part(vehicle, np.asarray(labels))
            mask, kind = self._support(vehicle, shape)
            mask &= road
            occupancy |= mask
            output_vehicles.append(vehicle)
            original_velocity = estimated / self.scale
            speed = float(np.linalg.norm(original_velocity)) if measured else float("nan")
            area = int(mask.sum())
            if measured and area:
                prepared.append((kind == "segmentation", float(vehicle.confidence), int(vehicle.id), mask, estimated))
                speeds.append(speed)
                speeds_by_part.setdefault(int(vehicle.part), []).append(speed)
            if observed:
                source_box = vehicle.box / np.tile(self.scale, 2)
                rows.append(dict(zip(VELOCITY_TRACK_FIELDS, (
                    round(t * self.fps) if frame_index is None else int(frame_index), t, int(vehicle.id),
                    vehicle.label, float(vehicle.confidence), vehicle.source, int(vehicle.part), *source_box.tolist(),
                    float(original_velocity[0]), float(original_velocity[1]), speed, bool(measured),
                    len(history.points) if history else 0, True, age, area, kind))))
        # One object owns every supported pixel. Averaging cars travelling in
        # opposite directions would manufacture a false stationary field.
        for _, _, _, mask, estimate in sorted(prepared, key=lambda item: (-item[0], -item[1], item[2])):
            claim = mask & ~support
            velocity[claim] = estimate
            support |= claim
        raw = np.where(support[..., None], velocity / self.fps, 0.0).astype(np.float32)
        mag = np.linalg.norm(raw, axis=2).astype(np.float32)
        source_speed = np.linalg.norm(velocity / self.scale, axis=2)
        moving = support & (source_speed > max(self.moving_threshold_px_s, 1e-8))
        clean = CleanFlow(raw, mag, np.where(moving, mag, 0).astype(np.float32), moving, road.astype(np.float32))
        observation_support = support.copy() if observed else np.zeros(shape, bool)
        clean.support = support
        clean.observation_support = observation_support
        clean.occupancy = occupancy
        clean.observed = bool(observed)
        clean.velocity_px_s = velocity
        clean.velocity_source = "yolo_tracks"
        clean.object_speeds_px_s = list(speeds)
        clean.part_speeds_px_s = {p: float(np.median(v)) for p, v in speeds_by_part.items()}
        result = VelocityFrame(clean, support, observation_support, occupancy, bool(observed), output_vehicles, rows,
                               speeds, float(np.mean(speeds)) if speeds else float("nan"),
                               float(np.median(speeds)) if speeds else float("nan"), clean.part_speeds_px_s, t)
        self._last_result = result
        return result
