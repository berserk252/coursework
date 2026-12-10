"""Separate, reviewed geometry and accident event annotation formats.

Geometry loaders never open an event/ground truth file. Missing annotations are
pending work, not negative labels. Only ``load_exclusion_mask(None, W, H)`` means
that an optional exclusion mask was not requested.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label}: требуется конечное число")
    return float(value)


def _frame_size(data):
    size = data.get("frame_size")
    if (not isinstance(size, list) or len(size) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in size)):
        raise ValueError("frame_size: требуется [ширина, высота] из положительных целых")
    if not isinstance(data.get("video"), str) or not data["video"].strip():
        raise ValueError("video: требуется имя видео")


def _reviewed(data, require_reviewed):
    if require_reviewed and data.get("reviewed") is not True:
        raise ValueError("разметка ещё не подтверждена (reviewed != true)")
    if "reviewed" in data and not isinstance(data["reviewed"], bool):
        raise ValueError("reviewed: требуется true или false")


def _polygon(points, label):
    if not isinstance(points, list) or len(points) < 3:
        raise ValueError(f"{label}: требуется не менее трёх вершин")
    converted = []
    for i, point in enumerate(points):
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError(f"{label}[{i}]: требуется [x, y]")
        pair = [_number(v, f"{label}[{i}]") for v in point]
        if any(v < 0 or v > 1 for v in pair):
            raise ValueError(f"{label}: координаты должны быть в [0, 1]")
        converted.append(pair)
    area2 = sum(a[0] * b[1] - b[0] * a[1]
                for a, b in zip(converted, converted[1:] + converted[:1]))
    if abs(area2) <= 1e-12:
        raise ValueError(f"{label}: полигон имеет нулевую площадь")


def validate_geometry(data, *, kind=None, require_reviewed=True):
    """Validate a road/exclusion document, returning the original dictionary.

    Roads require at least one polygon; explicitly reviewed exclusions may be
    empty. Old road documents can be opened for review with require_reviewed=False.
    """
    if not isinstance(data, dict):
        raise ValueError("разметка должна быть JSON-объектом")
    _frame_size(data)
    _reviewed(data, require_reviewed)
    if "events" in data:
        raise ValueError("ожидалась геометрия дороги/исключений, получена разметка событий")
    if kind is None:
        if ("parts" in data) == ("regions" in data):
            raise ValueError("требуется ровно одно поле parts или regions")
        kind = "roads" if "parts" in data else "exclusions"
    if kind not in ("roads", "exclusions"):
        raise ValueError(f"неизвестный тип геометрии: {kind}")
    key = "parts" if kind == "roads" else "regions"
    if ("regions" if key == "parts" else "parts") in data:
        raise ValueError("дорога и исключения должны храниться в разных файлах")
    polygons = data.get(key)
    if not isinstance(polygons, list) or (kind == "roads" and not polygons):
        raise ValueError(f"{key}: требуется {'непустой ' if kind == 'roads' else ''}список")
    if kind == "exclusions" and data.get("schema_version") != 1:
        raise ValueError("schema_version исключений должен быть 1")
    for i, polygon in enumerate(polygons):
        if not isinstance(polygon, dict) or not isinstance(polygon.get("name"), str) or not polygon["name"].strip():
            raise ValueError(f"{key}[{i}]: требуется непустое имя name")
        _polygon(polygon.get("points"), f"{key}[{i}].points")
        holes = polygon.get("holes", [])
        if kind == "exclusions" and holes:
            raise ValueError("исключения хранятся отдельными сплошными полигонами без holes")
        if not isinstance(holes, list):
            raise ValueError(f"{key}[{i}].holes: требуется список")
        for j, hole in enumerate(holes):
            _polygon(hole, f"{key}[{i}].holes[{j}]")
    return data


def load_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def annotation_geometry(path):
    """Load a reviewed road/exclusion JSON dict; never load event ground truth."""
    return validate_geometry(load_json(path))


def load_exclusion_mask(path, width, height):
    """Return bool[height,width], True=EXCLUDED; None alone means optional/empty.

    An explicit missing path raises FileNotFoundError. An existing unreviewed or
    malformed file raises ValueError. Coordinates follow RoadParts (x*W, y*H).
    """
    import cv2
    import numpy as np

    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (width, height)):
        raise ValueError("width и height должны быть положительными целыми")
    mask = np.zeros((height, width), dtype=np.uint8)
    if path is None:
        return mask.astype(bool)
    data = validate_geometry(load_json(path), kind="exclusions")
    for region in data["regions"]:
        pixels = np.rint(np.asarray(region["points"], dtype=float) * [width, height]).astype(np.int32)
        cv2.fillPoly(mask, [pixels], 1)
    return mask.astype(bool)


def _bbox(value, label):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{label}: требуется bbox [x1,y1,x2,y2]")
    box = [_number(v, label) for v in value]
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError(f"{label}: требуется 0 <= x1 < x2 <= 1, 0 <= y1 < y2 <= 1")
    return box


def validate_event_options(event, *, duration_s=None, label="event"):
    """Validate optional timing/localization fields after the event interval."""
    start, end = event["start_s"], event["end_s"]
    if "onset_known" in event and not isinstance(event["onset_known"], bool):
        raise ValueError(f"{label}.onset_known: требуется true или false")
    if "bbox_reference_time_s" in event:
        reference = _number(event["bbox_reference_time_s"], f"{label}.bbox_reference_time_s")
        if reference < 0 or (duration_s is not None and reference > duration_s + 1e-6):
            raise ValueError(f"{label}.bbox_reference_time_s: время вне видео")
    if "start_uncertainty_s" in event:
        interval = event["start_uncertainty_s"]
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            raise ValueError(f"{label}.start_uncertainty_s: требуется [lo, hi]")
        lo, hi = [_number(v, f"{label}.start_uncertainty_s") for v in interval]
        if not 0 <= lo <= start <= hi or (duration_s is not None and hi > duration_s + 1e-6):
            raise ValueError(f"{label}.start_uncertainty_s: интервал должен содержать start_s и лежать в видео")
    if "bbox_keyframes" in event:
        keyframes = event["bbox_keyframes"]
        if not isinstance(keyframes, list) or not keyframes:
            raise ValueError(f"{label}.bbox_keyframes: требуется непустой список")
        previous = -math.inf
        for index, keyframe in enumerate(keyframes):
            key = f"{label}.bbox_keyframes[{index}]"
            if not isinstance(keyframe, dict):
                raise ValueError(f"{key}: требуется объект")
            time = _number(keyframe.get("time_s"), f"{key}.time_s")
            if not start <= time <= end or time <= previous:
                raise ValueError(f"{key}: времена должны строго возрастать внутри события")
            if duration_s is not None and time > duration_s + 1e-6:
                raise ValueError(f"{key}.time_s: время вне видео")
            _bbox(keyframe.get("bbox_xyxy_norm"), f"{key}.bbox_xyxy_norm")
            previous = time


def event_bbox_at(event, time_s):
    """Return a new normalized bbox at source time for a validated event.

    Keyframe coordinates interpolate linearly; times outside their span clamp
    to the closest keyframe. Legacy events retain their static reference box.
    """
    time_s = _number(time_s, "time_s")
    keyframes = event.get("bbox_keyframes")
    if not keyframes:
        return list(event["bbox_xyxy_norm"])
    if time_s <= keyframes[0]["time_s"]:
        return list(keyframes[0]["bbox_xyxy_norm"])
    for left, right in zip(keyframes, keyframes[1:]):
        if time_s <= right["time_s"]:
            fraction = (time_s - left["time_s"]) / (right["time_s"] - left["time_s"])
            return [a + fraction * (b - a) for a, b in
                    zip(left["bbox_xyxy_norm"], right["bbox_xyxy_norm"])]
    return list(keyframes[-1]["bbox_xyxy_norm"])


def validate_events(data, *, duration_s=None, require_reviewed=True):
    """Validate reviewed references; preserve explicit AI/human provenance."""
    if not isinstance(data, dict):
        raise ValueError("разметка событий должна быть JSON-объектом")
    _frame_size(data)
    _reviewed(data, require_reviewed)
    if "human_reviewed" in data and not isinstance(data["human_reviewed"], bool):
        raise ValueError("human_reviewed: требуется true или false")
    if "reviewer_type" in data and (not isinstance(data["reviewer_type"], str) or not data["reviewer_type"].strip()):
        raise ValueError("reviewer_type: требуется непустая строка")
    if data.get("schema_version") != 1:
        raise ValueError("schema_version событий должен быть 1")
    if "parts" in data or "regions" in data:
        raise ValueError("события должны храниться отдельно от геометрии")
    events = data.get("events")
    if not isinstance(events, list):
        raise ValueError("events: требуется список")
    if duration_s is not None and _number(duration_s, "duration_s") <= 0:
        raise ValueError("duration_s должен быть положительным")
    seen = set()
    for i, event in enumerate(events):
        if not isinstance(event, dict) or not isinstance(event.get("id"), str) or not event["id"].strip():
            raise ValueError(f"events[{i}]: требуется непустой id")
        if event["id"] in seen:
            raise ValueError(f"повторяется id события: {event['id']}")
        seen.add(event["id"])
        start = _number(event.get("start_s"), f"events[{i}].start_s")
        end = _number(event.get("end_s"), f"events[{i}].end_s")
        if not 0 <= start < end:
            raise ValueError(f"events[{i}]: требуется 0 <= start_s < end_s")
        if duration_s is not None and end > duration_s + 1e-6:
            raise ValueError(f"events[{i}]: конец позже длительности видео")
        _bbox(event.get("bbox_xyxy_norm"), f"events[{i}].bbox_xyxy_norm")
        validate_event_options(event, duration_s=duration_s, label=f"events[{i}]")
    return data


def atomic_write_json(path, data):
    """Replace one annotation atomically; interruption preserves the old file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".tmp",
                                         prefix=f".{destination.name}.", dir=destination.parent,
                                         delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
