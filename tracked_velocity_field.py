"""Causal, geometry-bounded affine estimates of conditional vehicle velocity.

This is a spatial estimate of v(x,y), not occupancy-weighted motion flux q.
One current observation per track contributes to a fit. No event labels,
images, future observations, accumulated trajectory points, or neural models
are inputs. Estimated field support must never replace raw detector support
or occupancy in a stop/incident detector.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import math
from typing import Mapping, Sequence

import cv2
import numpy as np


REASONS = {
    0: "estimated",
    1: "outside_manual_part",
    2: "no_snapshot",
    3: "stale_snapshot",
    4: "insufficient_distinct_tracks",
    5: "outside_local_convex_hull",
    6: "rank_deficient_geometry",
    7: "ill_conditioned_geometry",
    8: "low_effective_sample_size",
    9: "invalid_fit",
    10: "fresh_snapshot_without_usable_velocity",
}


@dataclass(frozen=True)
class TrackVelocityObservation:
    track_id: int | str
    time_s: float
    point_xy: Sequence[float]
    velocity_xy_px_s: Sequence[float]
    confidence: float = 1.0
    part: int | None = None
    velocity_valid: bool = True


@dataclass(frozen=True)
class FieldSettings:
    cell: int
    radius_px: float
    min_samples: int = 4
    min_effective_samples: float = 3.2
    max_neighbors: int = 16
    max_condition: float = 100.0
    max_age_s: float = 0.4
    min_part_fraction: float = 0.5
    cohort_tolerance_s: float = 1e-6
    source_scale_xy: tuple[float, float] = (1.0, 1.0)


@dataclass
class ReconstructedVelocityField:
    grid_velocity_px_s: np.ndarray
    jacobian_processing_per_s: np.ndarray
    jacobian_source_per_s: np.ndarray
    divergence_per_s: np.ndarray
    curl_source_per_s: np.ndarray
    estimated_mask: np.ndarray
    confidence: np.ndarray
    neighbor_count: np.ndarray
    effective_sample_size: np.ndarray
    condition_number: np.ndarray
    residual_rms_px_s: np.ndarray
    grid_part: np.ndarray
    reason: np.ndarray
    age_s: float | None
    diagnostics: dict

    @property
    def curl_processing_per_s(self):
        return self.jacobian_processing_per_s[..., 1, 0] - self.jacobian_processing_per_s[..., 0, 1]


def jacobian_to_source(jacobian, source_scale_xy):
    """Return S^-1 J_processing S, for processing_position=S*source_position.

    Trace is unchanged. Curl is generally not invariant to an anisotropic S.
    The last two axes are [output velocity component, input coordinate].
    """
    value = np.asarray(jacobian, dtype=np.float64)
    scale = np.broadcast_to(np.asarray(source_scale_xy, dtype=np.float64), (2,))
    if value.shape[-2:] != (2, 2) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Expected (...,2,2) Jacobian and positive finite source_scale_xy")
    return value * (scale[None, :] / scale[:, None])


class TrackedVelocityField:
    """Local affine weighted least squares at manual-road grid centers.

    Input positions and velocities use processing-image pixels and px/s.
    ``update(t, rows)`` replaces the complete fresh snapshot, including misses;
    ``update(t, [])`` clears it. ``update(t, None)`` may hold the last snapshot
    for max_age_s, with unchanged spatial anchors and an age quality penalty.
    It neither advects points nor accumulates historical points into samples.

    Fixed, data-independent defaults are geometric/numerical guards, not
    thresholds selected using evaluation events or precision/recall. Confidence
    is a relative diagnostic quality score, not a calibrated probability or CI.
    """

    def __init__(self, labels, cell=24, radius_px=None, min_samples=4,
                 min_effective_samples=3.2, max_neighbors=16, max_condition=100.,
                 max_age_s=.4, min_part_fraction=.5, cohort_tolerance_s=1e-6,
                 source_scale_xy=(1., 1.)):
        labels = np.asarray(labels)
        if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("labels must be an integer image: -1 outside, nonnegative manual part IDs")
        if type(cell) is not int or cell < 1 or min(labels.shape) < cell:
            raise ValueError("cell must fit the processing image")
        radius = float(6 * cell if radius_px is None else radius_px)
        scale = tuple(np.broadcast_to(np.asarray(source_scale_xy, float), (2,)).tolist())
        if (not all(math.isfinite(v) for v in (radius, min_effective_samples, max_condition,
                max_age_s, min_part_fraction, cohort_tolerance_s, *scale))
                or radius <= 0 or type(min_samples) is not int or min_samples < 4
                or type(max_neighbors) is not int or max_neighbors < min_samples
                or not 3 < min_effective_samples <= min_samples
                or max_condition <= 1 or max_age_s < 0
                or not 0 < min_part_fraction <= 1 or cohort_tolerance_s < 0
                or min(scale) <= 0):
            raise ValueError("Invalid geometric, numerical, temporal or coordinate settings")
        self.settings = FieldSettings(cell, radius, min_samples, min_effective_samples,
            max_neighbors, max_condition, max_age_s, min_part_fraction, cohort_tolerance_s, scale)
        self.labels = labels.astype(np.int32, copy=True)
        self.labels.flags.writeable = False
        self.height, self.width = self.labels.shape
        self.shape = (self.height // cell, self.width // cell)
        yy, xx = np.mgrid[:self.shape[0], :self.shape[1]]
        self.grid_points_xy = np.stack(((xx + .5) * cell, (yy + .5) * cell), axis=-1)
        self.grid_part = np.full(self.shape, -1, np.int32)
        self._components = np.zeros(self.labels.shape, np.int32)
        component_offset = 0
        for part in np.unique(self.labels[self.labels >= 0]):
            count, components = cv2.connectedComponents((self.labels == part).astype(np.uint8), connectivity=8)
            selected = components > 0
            self._components[selected] = components[selected] + component_offset
            component_offset += count - 1
        self._grid_component = np.zeros(self.shape, np.int32)
        for row, col in np.ndindex(self.shape):
            x, y = self.grid_points_xy[row, col]
            part = int(self.labels[int(y), int(x)])
            region = self.labels[row * cell:(row + 1) * cell, col * cell:(col + 1) * cell]
            if part >= 0 and float((region == part).mean()) >= min_part_fraction:
                self.grid_part[row, col] = part
                self._grid_component[row, col] = self._components[int(y), int(x)]
        self.reset()

    def reset(self):
        """Clear time/track state after a cut or invalid source image."""
        self._last_query_time = None
        self._snapshot_time = None
        self._snapshot = []
        self._snapshot_diagnostics = {}
        self._cached_spatial_result = None

    def metadata(self):
        return {
            "method": "local_affine_weighted_least_squares_v1",
            "field_quantity": "conditional_vehicle_velocity_v",
            "not_equivalent_to": "occupancy_weighted_motion_flux_q",
            "settings": asdict(self.settings),
            "grid_shape": list(self.shape),
            "grid_centers": "(column+.5,row+.5)*cell in processing-image pixels",
            "coordinate_units": "processing-image pixels; velocity processing px/s",
            "jacobian_axes": "[output velocity component, input position coordinate]",
            "derivative_units": "1/s; image coordinates, y points down",
            "source_jacobian_transform": "S^-1 J_processing S; source curl=J_source[1,0]-J_source[0,1]",
            "fit_design": "X=[1,(x-query_x)/radius,(y-query_y)/radius]",
            "weight_kernel": "confidence * (1-(distance/radius)^2)^2 for distance<radius",
            "condition_definition": "2-norm condition of sqrt(normalized_weights)*X, not normal-equation condition",
            "geometric_support": "same manual part and connected component, in radius, line of sight, query inside local convex hull",
            "temporal_policy": "one latest snapshot, one vote per track ID; bounded hold without advection or historical accumulation; fresh empty clears",
            "unknown_values": "NaN field/Jacobian/derivatives with estimated_mask=false",
            "confidence_uncalibrated": True,
            "confidence_definition": "confidence mean * effective sample quality * inverse sqrt(condition) * spatial kernel quality * residual quality * exp(-age/max_age)",
            "raw_observation_support_or_occupancy_modified": False,
            "event_labels_used": False,
            "limitations": [
                "Affine interpolation estimates a conditional velocity field; it does not observe vehicles in the interpolated area.",
                "At least four sufficiently noncollinear tracks are required; sparse or lane-collinear geometry remains unavailable.",
                "Image-plane derivatives are not physical road-plane kinematics without camera calibration.",
                "Fit residual and confidence are diagnostics, not calibrated uncertainty; a coherent measurement bias can remain undetected.",
                "Held snapshots are stale within a bounded interval, explicitly aged, and never additional spatial observations.",
            ],
            "reason_codes": dict(REASONS),
        }

    def _replace_snapshot(self, time_s, observations):
        rows = []
        invalid_time = 0
        for raw in observations:
            if isinstance(raw, Mapping):
                try:
                    raw = TrackVelocityObservation(**raw)
                except TypeError as exc:
                    raise ValueError("Unexpected/missing velocity observation fields") from exc
            if not isinstance(raw, TrackVelocityObservation):
                raise ValueError("Expected TrackVelocityObservation or its explicit field mapping")
            try:
                timestamp = float(raw.time_s)
            except (TypeError, ValueError):
                invalid_time += 1
                continue
            if not math.isfinite(timestamp):
                invalid_time += 1
                continue
            if timestamp < 0:
                raise ValueError("Observation time must be nonnegative")
            if timestamp > time_s + 1e-9:
                raise ValueError("Future observation supplied to a causal field reconstruction")
            rows.append((raw, timestamp))
        newest = max((timestamp for _, timestamp in rows), default=time_s)
        if self._snapshot_time is not None and newest < self._snapshot_time - self.settings.cohort_tolerance_s:
            raise ValueError("Fresh snapshot time moved backwards; reset after a cut")
        kept = {}
        rejected = dict(nonfinite_time=invalid_time, older_cohort=0, invalid_velocity=0,
                        invalid_position_or_confidence=0, outside_manual_part=0,
                        declared_part_mismatch=0, duplicate_track=0)
        for raw, timestamp in rows:
            if newest - timestamp > self.settings.cohort_tolerance_s:
                rejected['older_cohort'] += 1
                continue
            try:
                velocity = np.asarray(raw.velocity_xy_px_s, dtype=np.float64)
                point = np.asarray(raw.point_xy, dtype=np.float64)
            except (TypeError, ValueError):
                rejected['invalid_position_or_confidence'] += 1
                continue
            try:
                confidence = float(raw.confidence)
            except (TypeError, ValueError):
                confidence = math.nan
            if (not isinstance(raw.velocity_valid, (bool, np.bool_)) or not raw.velocity_valid
                    or velocity.shape != (2,) or not np.isfinite(velocity).all()):
                rejected['invalid_velocity'] += 1
                continue
            if (point.shape != (2,) or not np.isfinite(point).all()
                    or not math.isfinite(confidence) or not 0 < confidence <= 1
                    or not 0 <= point[0] < self.width or not 0 <= point[1] < self.height):
                rejected['invalid_position_or_confidence'] += 1
                continue
            x, y = np.floor(point).astype(int)
            part, component = int(self.labels[y, x]), int(self._components[y, x])
            if part < 0:
                rejected['outside_manual_part'] += 1
                continue
            if raw.part is not None and raw.part != part:
                rejected['declared_part_mismatch'] += 1
                continue
            if (not isinstance(raw.track_id, (int, np.integer, str))
                    or isinstance(raw.track_id, bool) or not str(raw.track_id)):
                rejected['invalid_position_or_confidence'] += 1
                continue
            ident = str(raw.track_id)
            sample = dict(track_id=ident, point=point, velocity=velocity,
                          confidence=confidence, part=part, component=component)
            if ident in kept:
                rejected['duplicate_track'] += 1
                # One vote only. Prefer the more confident observation, with a
                # stable numeric tie-break, independent of input row ordering.
                old = kept[ident]
                key = lambda v: (v['confidence'], *v['point'], *v['velocity'])
                if key(sample) <= key(old):
                    continue
            kept[ident] = sample
        self._snapshot_time = newest
        self._snapshot = [kept[key] for key in sorted(kept)]
        self._cached_spatial_result = None
        self._snapshot_diagnostics = dict(input_rows=len(rows) + invalid_time,
            usable_distinct_tracks=len(kept), rejected_rows=rejected)

    def _line_of_sight(self, query, point, part):
        # Super-sample the segment and check all pixel-corner neighbors. This
        # conservatively prevents crossing even a one-pixel excluded strip.
        steps = max(1, int(math.ceil(float(np.max(np.abs(point - query))) * 2)))
        positions = query + np.linspace(0., 1., steps + 1)[:, None] * (point - query)
        lower = np.floor(positions).astype(int)
        upper = np.ceil(positions).astype(int)
        for x, y in ((lower[:, 0], lower[:, 1]), (lower[:, 0], upper[:, 1]),
                     (upper[:, 0], lower[:, 1]), (upper[:, 0], upper[:, 1])):
            if np.any(self.labels[np.clip(y, 0, self.height - 1), np.clip(x, 0, self.width - 1)] != part):
                return False
        return True

    def update(self, time_s, observations=None):
        time_s = float(time_s)
        if not math.isfinite(time_s) or time_s < 0:
            raise ValueError("Query time must be finite and nonnegative")
        if self._last_query_time is not None and time_s < self._last_query_time - 1e-9:
            raise ValueError("Query time moved backwards; reset after a cut")
        if observations is not None:
            self._replace_snapshot(time_s, observations)
        self._last_query_time = time_s
        age = None if self._snapshot_time is None else max(0., time_s - self._snapshot_time)
        if (observations is None and self._cached_spatial_result is not None
                and age is not None and age <= self.settings.max_age_s + 1e-9):
            held = copy.deepcopy(self._cached_spatial_result)
            previous_age = held.age_s
            decay = (math.exp(-(age - previous_age) / self.settings.max_age_s)
                     if self.settings.max_age_s else 1.)
            held.confidence *= decay
            held.age_s = age
            held.diagnostics.update(query_time_s=time_s, age_s=age,
                fresh_snapshot_supplied=False, reused_spatial_fit=True)
            return held
        if age is not None and age > self.settings.max_age_s + 1e-9:
            self._cached_spatial_result = None
        shape = self.shape
        nan = lambda extra=(): np.full(shape + extra, np.nan, dtype=np.float64)
        result = ReconstructedVelocityField(nan((2,)), nan((2, 2)), nan((2, 2)),
            nan(), nan(), np.zeros(shape, bool), np.zeros(shape, np.float64),
            np.zeros(shape, np.uint16), nan(), nan(), nan(), self.grid_part.copy(),
            np.full(shape, 1, np.uint8), age, {})
        query_mask = self.grid_part >= 0
        eligible = self._snapshot
        los_rejected = 0
        if self._snapshot_time is None:
            result.reason[query_mask] = 2
        elif age > self.settings.max_age_s + 1e-9:
            result.reason[query_mask] = 3
        elif not eligible:
            result.reason[query_mask] = 10
        else:
            points = np.asarray([s['point'] for s in eligible])
            velocities = np.asarray([s['velocity'] for s in eligible])
            confidences = np.asarray([s['confidence'] for s in eligible])
            parts = np.asarray([s['part'] for s in eligible])
            components = np.asarray([s['component'] for s in eligible])
            radius = self.settings.radius_px
            age_quality = math.exp(-age / self.settings.max_age_s) if self.settings.max_age_s else 1.
            for row, col in zip(*np.nonzero(query_mask)):
                query = self.grid_points_xy[row, col]
                distance = np.linalg.norm(points - query, axis=1)
                candidates = np.flatnonzero((parts == self.grid_part[row, col])
                    & (components == self._grid_component[row, col]) & (distance < radius))
                candidates = sorted(candidates, key=lambda i: (distance[i], eligible[i]['track_id']))
                selected = []
                for index in candidates:
                    if self._line_of_sight(query, points[index], int(self.grid_part[row, col])):
                        selected.append(index)
                        if len(selected) >= self.settings.max_neighbors:
                            break
                    else:
                        los_rejected += 1
                selected = np.asarray(selected, dtype=int)
                result.neighbor_count[row, col] = len(selected)
                if len(selected) < self.settings.min_samples:
                    result.reason[row, col] = 4
                    continue
                offset = (points[selected] - query) / radius
                kernel = (1. - (distance[selected] / radius) ** 2) ** 2
                weights = confidences[selected] * kernel
                weights /= weights.sum()
                effective = float(1. / np.sum(weights ** 2))
                result.effective_sample_size[row, col] = effective
                design = np.column_stack([np.ones(len(selected)), offset])
                weighted_design = np.sqrt(weights)[:, None] * design
                try:
                    coefficients, _, rank, singular = np.linalg.lstsq(weighted_design,
                        np.sqrt(weights)[:, None] * velocities[selected], rcond=1e-10)
                except np.linalg.LinAlgError:
                    result.reason[row, col] = 9
                    continue
                if rank != 3 or len(singular) != 3 or singular[-1] <= 0:
                    result.reason[row, col] = 6
                    continue
                condition = float(singular[0] / singular[-1])
                result.condition_number[row, col] = condition
                if condition > self.settings.max_condition:
                    result.reason[row, col] = 7
                    continue
                if effective < self.settings.min_effective_samples:
                    result.reason[row, col] = 8
                    continue
                hull = cv2.convexHull(offset.astype(np.float32))
                if len(hull) < 3 or cv2.pointPolygonTest(hull, (0., 0.), True) < -1e-8:
                    result.reason[row, col] = 5
                    continue
                jacobian = coefficients[1:, :].T / radius
                source_jacobian = jacobian_to_source(jacobian, self.settings.source_scale_xy)
                residual = velocities[selected] - design @ coefficients
                rms = float(np.sqrt(np.sum(weights * np.sum(residual ** 2, axis=1))))
                velocity_rms = float(np.sqrt(np.sum(weights * np.sum(velocities[selected] ** 2, axis=1))))
                fit_quality = 1. / (1. + (rms / max(1., velocity_rms)) ** 2)
                quality = float(np.sum(weights * confidences[selected])
                    * min(1., effective / self.settings.min_samples)
                    / math.sqrt(condition) * np.sum(weights * kernel) * fit_quality * age_quality)
                if not np.isfinite(coefficients).all() or not np.isfinite(source_jacobian).all() or not math.isfinite(quality):
                    result.reason[row, col] = 9
                    continue
                result.grid_velocity_px_s[row, col] = coefficients[0]
                result.jacobian_processing_per_s[row, col] = jacobian
                result.jacobian_source_per_s[row, col] = source_jacobian
                result.divergence_per_s[row, col] = float(np.trace(source_jacobian))
                result.curl_source_per_s[row, col] = source_jacobian[1, 0] - source_jacobian[0, 1]
                result.residual_rms_px_s[row, col] = rms
                result.confidence[row, col] = float(np.clip(quality, 0., 1.))
                result.estimated_mask[row, col] = True
                result.reason[row, col] = 0
        unique_reasons, reason_counts = np.unique(result.reason, return_counts=True)
        road_queries = int(query_mask.sum())
        result.diagnostics = {
            **self._snapshot_diagnostics,
            "query_time_s": time_s,
            "snapshot_time_s": self._snapshot_time,
            "age_s": age,
            "fresh_snapshot_supplied": observations is not None,
            "reused_spatial_fit": False,
            "stored_spatial_track_count": len(self._snapshot),
            "line_of_sight_rejected_candidates": los_rejected,
            "grid_cells": int(np.prod(shape)),
            "manual_part_grid_cells": road_queries,
            "estimated_cells": int(result.estimated_mask.sum()),
            "coverage_of_manual_part_grid": float(result.estimated_mask.sum() / road_queries) if road_queries else 0.,
            "reason_counts": {REASONS[int(k)]: int(v) for k, v in zip(unique_reasons, reason_counts)},
            "field_quantity": "conditional_vehicle_velocity_v",
            "confidence_uncalibrated": True,
            "raw_support_modified": False,
        }
        if eligible and age is not None and age <= self.settings.max_age_s + 1e-9:
            # Callers may adapt arrays for visualization. Keep an isolated
            # baseline so in-place edits cannot corrupt subsequent holds.
            self._cached_spatial_result = copy.deepcopy(result)
        return result
