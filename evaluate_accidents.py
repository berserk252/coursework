"""Evaluate complete, per-source-frame accident predictions against reviewed labels.

Example::

    python evaluate_accidents.py --manifest dataset_manifest.json \
        --predictions optical_flow=results/flow/predictions \
        --predictions yolo_tracking=results/tracking/predictions \
        --output-dir results/evaluation

Each prediction JSONL row contains ``video_id``, ``frame`` (zero based),
``time_s=frame/fps``, boolean ``incident``, and ``boxes_xyxy_norm``. There must
be one row for EVERY source frame, including frame zero and frames with no
alert. A prediction argument is one JSONL file containing all videos, or a
directory containing one ``<video_id>.jsonl`` file per video.

Labels are read only here, never supplied to a detector. An existing reviewed
annotation with ``events: []`` is a verified negative. Missing labels are not
negatives. By default, missing/unreviewed labels or incomplete predictions
block evaluation; --partial explicitly excludes affected videos and labels
the report incomplete.

Event matching is temporal, with inclusive interval ends. The first alert
within an event is its detection. Earlier alerts never become a zero delay.
When events overlap, greedily assign bbox/event pairs in increasing center
distance (ties: event ID, box index), at most one of each per frame. There is
NO spatial acceptance threshold: a wrong-location temporal detection has a
large reported center error. A classifier alert without boxes can match one
event per frame (earliest start, then event ID), with localization unavailable.
Video-level precision/recall use *any* alert in a video, independently of this
event matching. This deliberately exposes early false alerts even when the
binary video classification is TP.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

from accident_annotations import event_bbox_at, validate_event_options


class EvaluationError(ValueError):
    """Input is invalid or insufficient for the requested evaluation scope."""


@dataclass(frozen=True)
class Event:
    id: str
    start_s: float
    end_s: float
    box: tuple[float, float, float, float]
    onset_known: bool = True
    annotation: dict[str, Any] = field(default_factory=dict, compare=False)

    def box_at(self, time_s: float) -> tuple[float, ...]:
        return tuple(event_bbox_at(self.annotation or {"bbox_xyxy_norm": self.box}, time_s))


@dataclass(frozen=True)
class Video:
    id: str
    filename: str
    width: int
    height: int
    fps: float
    frames: int
    duration_s: float
    annotation_path: Path | None


@dataclass(frozen=True)
class Alert:
    frame: int
    time_s: float
    boxes: tuple[tuple[float, float, float, float], ...]


@dataclass
class Predictions:
    alerts: dict[str, list[Alert]]
    counts: dict[str, int]
    issues: dict[str, list[str]] = field(default_factory=dict)
    files: list[dict[str, str]] = field(default_factory=list)


def _fail(message: str) -> None:
    raise EvaluationError(message)


def _number(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{context}: expected a finite number")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        _fail(f"{context}: expected a finite number")
    if not math.isfinite(number):
        _fail(f"{context}: expected a finite number")
    return number


def _integer(value: Any, context: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        _fail(f"{context}: expected an integer >= {minimum}")
    return value


def _box(value: Any, context: str) -> tuple[float, float, float, float]:
    if not isinstance(value, list) or len(value) != 4:
        _fail(f"{context}: expected [x1, y1, x2, y2] in normalized coordinates")
    box = tuple(_number(item, context) for item in value)
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        _fail(f"{context}: bbox must have positive area and coordinates in [0, 1]")
    return box


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        _fail(f"Cannot read JSON {path}: {exc}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _schema_one(document: Any, context: str) -> None:
    if not isinstance(document, dict) or type(document.get("schema_version")) is not int or document["schema_version"] != 1:
        _fail(f"{context}: expected schema_version: 1")


def load_manifest(path: str | Path) -> list[Video]:
    """Read video metadata without reading any source video or detector settings."""
    path = Path(path).resolve()
    document = _read_json(path)
    _schema_one(document, str(path))
    items = document.get("videos")
    if not isinstance(items, list) or not items:
        _fail(f"{path}: videos must be a nonempty list")
    videos = []
    seen_ids, seen_filenames = set(), set()
    for index, item in enumerate(items):
        context = f"{path}: videos[{index}]"
        if not isinstance(item, dict):
            _fail(f"{context}: expected an object")
        video_id, filename = item.get("id"), item.get("filename")
        if (not isinstance(video_id, str) or not video_id or video_id in (".", "..")
                or Path(video_id).name != video_id or "\\" in video_id
                or any(ord(char) < 32 for char in video_id)):
            _fail(f"{context}: id must be a nonempty safe filename stem")
        if not isinstance(filename, str) or not filename:
            _fail(f"{context}: filename is required")
        if video_id in seen_ids or filename in seen_filenames:
            _fail(f"{context}: duplicate video id or filename")
        seen_ids.add(video_id)
        seen_filenames.add(filename)
        width = _integer(item.get("width"), f"{context}.width", 1)
        height = _integer(item.get("height"), f"{context}.height", 1)
        frames = _integer(item.get("frames"), f"{context}.frames", 1)
        fps = _number(item.get("fps"), f"{context}.fps")
        duration = _number(item.get("duration_s"), f"{context}.duration_s")
        if fps <= 0 or duration <= 0:
            _fail(f"{context}: fps and duration_s must be positive")
        # The last frame must lie within the declared source duration.
        if (frames - 1) / fps > duration + 1e-6:
            _fail(f"{context}: duration_s ends before the last source frame")
        annotation = item.get("event_annotation")
        if annotation is not None and (not isinstance(annotation, str) or not annotation):
            _fail(f"{context}.event_annotation: expected a path or null")
        annotation_path = None
        if annotation is not None:
            annotation_path = Path(annotation)
            if not annotation_path.is_absolute():
                annotation_path = path.parent / annotation_path
            annotation_path = annotation_path.resolve()
        videos.append(Video(video_id, filename, width, height, fps, frames, duration, annotation_path))
    return videos


def _load_events(video: Video) -> tuple[list[Event] | None, str | None, dict | None]:
    path = video.annotation_path
    if path is None or not path.is_file():
        return None, "missing event annotation", None
    document = _read_json(path)
    _schema_one(document, str(path))
    reviewed = document.get("reviewed")
    if type(reviewed) is not bool:
        _fail(f"{path}: reviewed must be a boolean")
    if not reviewed:
        return None, "event annotation is not manually reviewed and has no completed assistant review", None
    if "human_reviewed" in document and type(document["human_reviewed"]) is not bool:
        _fail(f"{path}: human_reviewed must be a boolean")
    reviewer = document.get("reviewer_type", "unspecified")
    if not isinstance(reviewer, str) or not reviewer.strip():
        _fail(f"{path}: reviewer_type must be a nonempty string")
    if document.get("video") != video.filename:
        _fail(f"{path}: video does not match manifest filename {video.filename!r}")
    frame_size = document.get("frame_size")
    if (not isinstance(frame_size, list) or len(frame_size) != 2
            or any(type(value) is not int for value in frame_size)
            or frame_size != [video.width, video.height]):
        _fail(f"{path}: frame_size must match manifest [{video.width}, {video.height}]")
    items = document.get("events")
    if not isinstance(items, list):
        _fail(f"{path}: events must be a list (empty only for a reviewed negative)")
    events, seen = [], set()
    for index, item in enumerate(items):
        context = f"{path}: events[{index}]"
        if not isinstance(item, dict):
            _fail(f"{context}: expected an object")
        event_id = item.get("id")
        if not isinstance(event_id, str) or not event_id or event_id in seen:
            _fail(f"{context}: event id must be a unique nonempty string")
        seen.add(event_id)
        start = _number(item.get("start_s"), f"{context}.start_s")
        end = _number(item.get("end_s"), f"{context}.end_s")
        if not (0 <= start <= end <= video.duration_s + 1e-6):
            _fail(f"{context}: require 0 <= start_s <= end_s <= duration_s")
        box = _box(item.get("bbox_xyxy_norm"), context)
        try:
            validate_event_options(item, duration_s=video.duration_s, label=context)
        except ValueError as exc:
            _fail(str(exc))
        events.append(Event(event_id, start, end, box, item.get("onset_known", True), item))
    provenance = {"reviewer_type": reviewer, "human_reviewed": document.get("human_reviewed")}
    return sorted(events, key=lambda event: (event.start_s, event.id)), None, provenance


def load_predictions(path: str | Path, videos: list[Video]) -> Predictions:
    """Validate full source-frame coverage, retaining alert frames only in memory."""
    path = Path(path).resolve()
    by_id = {video.id: video for video in videos}
    result = Predictions({video.id: [] for video in videos}, {video.id: 0 for video in videos})
    previous_frame = {video.id: -1 for video in videos}
    files: list[tuple[Path, str | None]] = []
    if path.is_dir():
        for video in videos:
            direct = path / f"{video.id}.jsonl"
            candidates = [direct] if direct.is_file() else sorted(path.rglob(f"{video.id}.jsonl"))
            candidates = [candidate for candidate in candidates if candidate.is_file()]
            if len(candidates) > 1:
                _fail(f"{path}: ambiguous prediction files for {video.id}")
            if candidates:
                files.append((candidates[0], video.id))
    elif path.is_file():
        files.append((path, None))
    else:
        for video in videos:
            result.issues.setdefault(video.id, []).append(f"prediction path does not exist: {path}")
    for file_path, expected_id in files:
        try:
            stream = file_path.open(encoding="utf-8")
            with stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    context = f"{file_path}:{line_number}"
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        _fail(f"{context}: invalid JSON: {exc}")
                    if not isinstance(row, dict):
                        _fail(f"{context}: expected a JSON object")
                    video_id = row.get("video_id")
                    if not isinstance(video_id, str) or video_id not in by_id:
                        _fail(f"{context}: unknown video_id {video_id!r}")
                    if expected_id is not None and video_id != expected_id:
                        _fail(f"{context}: video_id must match filename {expected_id!r}")
                    video = by_id[video_id]
                    frame = _integer(row.get("frame"), f"{context}.frame")
                    if frame >= video.frames:
                        _fail(f"{context}: frame {frame} outside source range 0..{video.frames - 1}")
                    if frame <= previous_frame[video_id]:
                        _fail(f"{context}: duplicate or unsorted frame {frame} for {video_id}")
                    previous_frame[video_id] = frame
                    time_s = _number(row.get("time_s"), f"{context}.time_s")
                    if abs(time_s - frame / video.fps) > 1e-6:
                        _fail(f"{context}: time_s must equal source frame / fps ({frame / video.fps:.12g})")
                    incident = row.get("incident")
                    if type(incident) is not bool:
                        _fail(f"{context}: incident must be a boolean")
                    raw_boxes = row.get("boxes_xyxy_norm")
                    if not isinstance(raw_boxes, list):
                        _fail(f"{context}: boxes_xyxy_norm must be a list")
                    boxes = tuple(_box(box, f"{context}.boxes_xyxy_norm[{index}]")
                                  for index, box in enumerate(raw_boxes))
                    if not incident and boxes:
                        _fail(f"{context}: non-alert frames must have empty incident boxes")
                    result.counts[video_id] += 1
                    if incident:
                        result.alerts[video_id].append(Alert(frame, time_s, boxes))
        except (OSError, UnicodeError) as exc:
            _fail(f"Cannot read predictions {file_path}: {exc}")
        result.files.append({"path": str(file_path), "sha256": _sha256(file_path)})
    # Strict ordering and bounded frame indices make the count sufficient to
    # establish that every index, including frame zero, is present exactly once.
    for video in videos:
        count = result.counts[video.id]
        if count != video.frames:
            result.issues.setdefault(video.id, []).append(
                f"incomplete source-frame coverage: {count}/{video.frames} rows; require frames 0..{video.frames - 1}")
    return result


def _center_error(prediction: tuple[float, ...], truth: tuple[float, ...]) -> float:
    return math.hypot((prediction[0] + prediction[2] - truth[0] - truth[2]) / 2,
                      (prediction[1] + prediction[3] - truth[1] - truth[3]) / 2)


def _in_event(time_s: float, event: Event) -> bool:
    # A tiny arithmetic tolerance admits frame/fps round-off at an inclusive
    # boundary, without treating a genuinely earlier frame as a detection.
    return event.start_s - 1e-9 <= time_s <= event.end_s + 1e-9


def _episodes(frames: list[int]) -> int:
    return sum(index == 0 or frame != frames[index - 1] + 1 for index, frame in enumerate(frames))


def _evaluate_video(method: str, video: Video, events: list[Event], alerts: list[Alert]) -> tuple[dict, list[dict]]:
    matched: dict[str, tuple[Alert, tuple[float, ...] | None]] = {}
    false_frames, early_frames = [], []
    for alert in alerts:
        active = [event for event in events if _in_event(alert.time_s, event)]
        if not active:
            false_frames.append(alert.frame)
        if events and alert.time_s < events[0].start_s - 1e-9:
            early_frames.append(alert.frame)
        available = [event for event in active if event.id not in matched]
        if alert.boxes:
            pairs = sorted((_center_error(box, event.box_at(alert.time_s)), event.id, index, event)
                           for event in available for index, box in enumerate(alert.boxes))
            used_boxes = set()
            for _, event_id, index, event in pairs:
                if event_id in matched or index in used_boxes:
                    continue
                matched[event.id] = (alert, alert.boxes[index])
                used_boxes.add(index)
        elif available:
            event = min(available, key=lambda item: (item.start_s, item.id))
            matched[event.id] = (alert, None)
    event_rows = []
    for event in events:
        match = matched.get(event.id)
        alert, box = match if match is not None else (None, None)
        truth_box = event.box_at(alert.time_s) if alert is not None else event.box
        event_rows.append({
            "method": method, "video_id": video.id, "filename": video.filename, "event_id": event.id,
            "real_start_s": event.start_s, "real_end_s": event.end_s,
            "onset_known": event.onset_known,
            "detected": alert is not None,
            "detected_start_s": alert.time_s if alert is not None else None,
            "detected_frame": alert.frame if alert is not None else None,
            "delay_s": max(0., alert.time_s - event.start_s) if alert is not None and event.onset_known else None,
            "center_error_norm": _center_error(box, truth_box) if box is not None else None,
            "localization_available": box is not None,
            "gt_bbox_xyxy_norm": list(truth_box),
            "pred_bbox_xyxy_norm": list(box) if box is not None else None,
        })
    actual, predicted = bool(events), bool(alerts)
    label = "TP" if actual and predicted else "FP" if predicted else "FN" if actual else "TN"
    row = {
        "method": method, "video_id": video.id, "filename": video.filename,
        "frames": video.frames, "fps": video.fps, "ground_truth_positive": actual,
        "predicted_positive": predicted, "video_classification": label,
        "event_count": len(events), "detected_events": len(matched), "missed_events": len(events) - len(matched),
        "real_event_starts_s": [event.start_s for event in events],
        "detected_event_starts_s": [row["detected_start_s"] for row in event_rows],
        "first_alert_s": alerts[0].time_s if alerts else None,
        "alert_frames": len(alerts), "false_alarm_frames_outside_events": len(false_frames),
        "false_alarm_episodes_outside_events": _episodes(false_frames),
        "pre_event_false_alarm_frames": len(early_frames),
        "pre_event_false_alarm_episodes": _episodes(early_frames),
    }
    return row, event_rows


def _statistics(values: list[float]) -> dict:
    return {"count": len(values), "min": min(values) if values else None,
            "median": statistics.median(values) if values else None,
            "max": max(values) if values else None}


def _divide(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _method_summary(video_rows: list[dict], event_rows: list[dict]) -> dict:
    counts = {label.lower(): sum(row["video_classification"] == label for row in video_rows)
              for label in ("TP", "FP", "FN", "TN")}
    tp, fp, fn, tn = (counts[label] for label in ("tp", "fp", "fn", "tn"))
    detected = [row for row in event_rows if row["detected"]]
    centers = [row["center_error_norm"] for row in detected if row["center_error_norm"] is not None]
    localization = _statistics(centers)
    localization.update({"mean": statistics.mean(centers) if centers else None,
                         "detected_without_boxes": len(detected) - len(centers),
                         "units": "normalized image coordinates; Euclidean center distance"})
    return {
        "evaluated_videos": len(video_rows),
        "video_metrics": dict(counts, precision=_divide(tp, tp + fp), recall=_divide(tp, tp + fn),
                              accuracy=_divide(tp + tn, len(video_rows))),
        "event_metrics": {
            "ground_truth_events": len(event_rows), "detected_events": len(detected),
            "missed_events": len(event_rows) - len(detected),
            "known_onset_events": sum(row["onset_known"] for row in event_rows),
            "unknown_onset_events": sum(not row["onset_known"] for row in event_rows),
            "detected_unknown_onset_events": sum(not row["onset_known"] for row in detected),
            "temporal_recall": _divide(len(detected), len(event_rows)),
            "delay_s": _statistics([row["delay_s"] for row in detected if row["delay_s"] is not None]),
            "center_error_norm": localization,
        },
        "false_alarms": {
            key: sum(row[key] for row in video_rows)
            for key in ("false_alarm_frames_outside_events", "false_alarm_episodes_outside_events",
                        "pre_event_false_alarm_frames", "pre_event_false_alarm_episodes")
        },
    }


POLICY = {
    "video_binary_decision": "positive iff any source frame has incident=true; independent of event matching",
    "event_matching": "first alert inside [start_s, end_s], both ends inclusive; no spatial rejection threshold",
    "overlapping_events": "greedy nearest center one-to-one bbox/event assignment per frame; ties event ID then bbox index",
    "classifier_without_boxes": "one active unmatched event per frame, earliest start then event ID; localization null",
    "delay": "detected_start_s - real_start_s for detected known-onset events only; missed or onset_known=false events are null and excluded from delay statistics",
    "localization": "sqrt((pred_cx-gt_cx)^2 + (pred_cy-gt_cy)^2) at first matching alert; GT bbox linearly interpolated between source-time keyframes, clamped outside their span; otherwise static bbox",
    "annotation_review": "reviewed=true accepts explicitly completed references; reviewer_type and human_reviewed identify provenance; assistant review is not human review",
    "wrong_location_alerts": "temporal matches remain detected; their center error is reported without thresholding",
    "false_alarms": "alert frames outside every annotated interval; pre-event count uses time < first event start",
    "no_detection_denominator": "precision/recall with zero denominator are null (not zero); event counts always reported",
    "partial": "videos without reviewed annotations or complete source-frame predictions excluded in entirety",
}


def evaluate(manifest_path: str | Path, predictions: dict[str, str | Path],
             output_dir: str | Path | None = None, partial: bool = False) -> dict:
    """Return a JSON-serializable summary; optionally write reviewable report files.

    ``partial=False`` refuses all incomplete inputs before writing any output.
    Malformed rows/annotations always fail, including in partial mode.
    """
    manifest_path = Path(manifest_path).resolve()
    videos = load_manifest(manifest_path)
    if not isinstance(predictions, dict) or not predictions:
        _fail("Provide at least one named prediction method")
    for method in predictions:
        if not isinstance(method, str) or not method.strip():
            _fail("Prediction method names must be nonempty strings")
    annotations, annotation_issues, annotation_files = {}, {}, {}
    for video in videos:
        events, reason, provenance = _load_events(video)
        if reason is not None:
            annotation_issues[video.id] = reason
        else:
            annotations[video.id] = events
            annotation_files[video.id] = {"path": str(video.annotation_path), "sha256": _sha256(video.annotation_path),
                                          **provenance}
    loaded = {method: load_predictions(path, videos) for method, path in predictions.items()}
    problems = [f"{video_id}: {reason}" for video_id, reason in annotation_issues.items()]
    for method, data in loaded.items():
        problems.extend(f"{method}/{video_id}: {reason}" for video_id, reasons in data.issues.items() for reason in reasons)
    if problems and not partial:
        _fail("Complete all-video evaluation refused:\n- " + "\n- ".join(problems)
              + "\nReview the missing inputs, or explicitly use --partial for an INCOMPLETE report.")
    reviewer_counts = {}
    for metadata in annotation_files.values():
        reviewer = metadata["reviewer_type"]
        reviewer_counts[reviewer] = reviewer_counts.get(reviewer, 0) + 1
    summary = {
        "schema_version": 1, "status": "incomplete" if problems else "complete",
        "all_videos_evaluated": not problems,
        "evaluation_scope": "partial" if problems else "all_videos",
        "partial_requested": bool(partial),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": {"path": str(manifest_path), "sha256": _sha256(manifest_path)},
        "expected_videos": len(videos), "expected_video_ids": [video.id for video in videos],
        "reviewed_annotations": annotation_files, "policy": POLICY,
        "annotation_review_provenance": {
            "reviewer_type_counts": reviewer_counts,
            "human_reviewed_true": sum(item["human_reviewed"] is True for item in annotation_files.values()),
            "human_reviewed_false": sum(item["human_reviewed"] is False for item in annotation_files.values()),
            "human_reviewed_unspecified": sum(item["human_reviewed"] is None for item in annotation_files.values()),
        },
        "incomplete_reasons": problems, "methods": {},
    }
    all_video_rows, all_event_rows = [], []
    for method, data in loaded.items():
        video_rows, event_rows, excluded = [], [], []
        for video in videos:
            reasons = ([annotation_issues[video.id]] if video.id in annotation_issues else []) + data.issues.get(video.id, [])
            if reasons:
                excluded.append({"video_id": video.id, "reasons": reasons})
                continue
            row, rows = _evaluate_video(method, video, annotations[video.id], data.alerts[video.id])
            video_rows.append(row)
            event_rows.extend(rows)
        method_summary = _method_summary(video_rows, event_rows)
        method_summary.update({"all_videos_evaluated": not excluded,
                               "evaluated_video_ids": [row["video_id"] for row in video_rows],
                               "excluded_videos": excluded, "prediction_files": data.files})
        summary["methods"][method] = method_summary
        all_video_rows.extend(video_rows)
        all_event_rows.extend(event_rows)
    if output_dir is not None:
        write_outputs(output_dir, summary, all_video_rows, all_event_rows)
    return summary


VIDEO_COLUMNS = ["method", "video_id", "filename", "frames", "fps", "ground_truth_positive", "predicted_positive",
                 "video_classification", "event_count", "detected_events", "missed_events", "real_event_starts_s",
                 "detected_event_starts_s", "first_alert_s", "alert_frames", "false_alarm_frames_outside_events",
                 "false_alarm_episodes_outside_events", "pre_event_false_alarm_frames", "pre_event_false_alarm_episodes"]
EVENT_COLUMNS = ["method", "video_id", "filename", "event_id", "real_start_s", "real_end_s", "onset_known", "detected",
                 "detected_start_s", "detected_frame", "delay_s", "center_error_norm", "localization_available",
                 "gt_bbox_xyxy_norm", "pred_bbox_xyxy_norm"]


def _format(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.6g}"


def render_report(summary: dict, event_rows: list[dict]) -> str:
    lines = ["ACCIDENT DETECTION EVALUATION", f"Status: {summary['status'].upper()}",
             f"Scope: {summary['evaluation_scope']}; manifest videos: {summary['expected_videos']}", ""]
    if summary["incomplete_reasons"]:
        lines.append("INCOMPLETE: these results cannot be presented as final all-video metrics.")
        lines.extend(f"- {reason}" for reason in summary["incomplete_reasons"])
        lines.append("")
    lines.append("ANNOTATION REVIEW PROVENANCE (assistant references are not human gold labels)")
    for video_id, metadata in summary["reviewed_annotations"].items():
        human = metadata["human_reviewed"]
        human_text = "unspecified" if human is None else str(human).lower()
        lines.append(f"- {video_id}: reviewer_type={metadata['reviewer_type']}; human_reviewed={human_text}")
    lines.append("")
    for method, result in summary["methods"].items():
        video, event = result["video_metrics"], result["event_metrics"]
        delay, center = event["delay_s"], event["center_error_norm"]
        lines.extend([
            f"Method: {method}; evaluated videos: {result['evaluated_videos']}/{summary['expected_videos']}",
            f"Video-level: TP={video['tp']} FP={video['fp']} FN={video['fn']} TN={video['tn']}; "
            f"precision={_format(video['precision'])}, recall={_format(video['recall'])}",
            f"Temporal event matches: {event['detected_events']}/{event['ground_truth_events']}; missed={event['missed_events']}",
            f"Unknown-onset events={event['unknown_onset_events']}; detected={event['detected_unknown_onset_events']}; excluded from delay statistics",
            f"Post-event delay, detected known-onset events only (n={delay['count']}): "
            f"min={_format(delay['min'])}, median={_format(delay['median'])}, max={_format(delay['max'])} s",
            f"Center error, normalized coordinates (n={center['count']}): mean={_format(center['mean'])}, "
            f"median={_format(center['median'])}; detected without boxes={center['detected_without_boxes']}",
            f"Pre-event false alert frames={result['false_alarms']['pre_event_false_alarm_frames']}; "
            f"alert frames outside all event intervals={result['false_alarms']['false_alarm_frames_outside_events']}", "",
        ])
    lines.extend(["OBSERVED VS DETECTED EVENT STARTS (seconds; N/A delay also means unknown onset)",
                  "method | video_id | event_id | onset_known | real_start_s | detected_start_s | delay_s | center_error_norm"])
    lines.extend(f"{row['method']} | {row['video_id']} | {row['event_id']} | {str(row['onset_known']).lower()} | {_format(row['real_start_s'])} | "
                 f"{_format(row['detected_start_s'])} | {_format(row['delay_s'])} | {_format(row['center_error_norm'])}"
                 for row in event_rows)
    lines.extend(["", "Evaluation rules:"])
    lines.extend(f"- {key}: {value}" for key, value in POLICY.items())
    return "\n".join(lines) + "\n"


def write_outputs(output_dir: str | Path, summary: dict, video_rows: list[dict], event_rows: list[dict]) -> None:
    """Write only into a new or empty report directory; never overwrite a run."""
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        _fail(f"Output directory must be new or empty (refusing to overwrite): {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows, columns in (("per_video.csv", video_rows, VIDEO_COLUMNS), ("events.csv", event_rows, EVENT_COLUMNS)):
        with (output_dir / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(value, ensure_ascii=False, allow_nan=False) if isinstance(value, list) else value
                                 for key, value in row.items()})
    with (output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    with (output_dir / "report.txt").open("x", encoding="utf-8") as stream:
        stream.write(render_report(summary, event_rows))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--predictions", action="append", required=True, metavar="METHOD=PATH",
                        help="JSONL file or directory of <video_id>.jsonl; repeat for each method")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--partial", action="store_true", help="Explicitly produce an INCOMPLETE report, excluding incomplete videos")
    args = parser.parse_args(argv)
    named_predictions = {}
    for argument in args.predictions:
        method, separator, path = argument.partition("=")
        if not separator or not method.strip() or not path or method in named_predictions:
            parser.error("--predictions requires a unique nonempty METHOD=PATH")
        named_predictions[method] = Path(path)
    try:
        summary = evaluate(args.manifest, named_predictions, args.output_dir, partial=args.partial)
    except (EvaluationError, OSError) as exc:
        print(f"Evaluation refused: {exc}", file=sys.stderr)
        return 2
    print(f"Evaluation {summary['status']}: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
