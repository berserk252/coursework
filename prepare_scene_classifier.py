#!/usr/bin/env python3
"""Freeze portable, source/camera-disjoint weak labels for scene classification.

The original ACCIDENT clips are opened on demand by the trainer. This command
creates JSON only; it never extracts a corpus of frames. The review sidecar can
record automated fingerprint checks, but must name that method honestly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

SCHEMA_VERSION = 1
LABEL_POLICY = "weak_supervision_v1"
PROTOCOLS = {
    "custom_44_video_holdout": "candidate_custom_grouped_split_after_known_holdout_filter",
    "official_in_distribution": "candidate_strict_original_disjoint_in_distribution_train",
    "official_geo_aware": "candidate_strict_original_disjoint_geo_aware_train",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def truth(value) -> bool:
    return value is True or str(value).strip().lower() in {"true", "1", "yes"}


def unresolved_source(value) -> bool:
    value = str(value).lower()
    return value.startswith(("unknown", "unresolved", "alias:")) or ":unresolved" in value or ":unknown" in value


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


class Components:
    def __init__(self):
        self.parent = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def make_windows(onset: float, duration: float, length: float = 1.0,
                 safety_gap: float = 1.0, per_class: int = 2) -> list[dict]:
    """Positive support is [+0.5,+3] s; no negative touches the onset gap."""
    if length <= 0 or safety_gap < 1.0 or per_class < 1:
        raise ValueError("length must be positive, safety gap >=1s, per_class >=1")
    if not (math.isfinite(onset) and math.isfinite(duration) and 0 <= onset < duration):
        raise ValueError("Invalid accident_time or duration")
    result = []
    last_negative_end = onset - safety_gap
    negative_count = min(per_class, max(0, int(last_negative_end // length)))
    if negative_count:
        for i in range(negative_count):
            end = length if negative_count == 1 else length + i * (last_negative_end - length) / (negative_count - 1)
            result.append({"start_s": round(end - length, 6), "end_s": round(end, 6), "label": 0})
    last_positive_start = min(onset + 3.0, duration - 0.001) - length
    positive_count = min(per_class, max(0, int((last_positive_start - onset - 0.5 + 1e-8) // length) + 1))
    for i in range(positive_count):
        start = onset + 0.5 + i * length
        result.append({"start_s": round(start, 6), "end_s": round(start + length, 6), "label": 1})
    return result


def split_groups(groups: list[str], fraction: float, seed: int) -> dict[str, str]:
    if not 0 < fraction < 1 or len(groups) < 2:
        raise ValueError("Need at least two permitted groups and 0<validation_fraction<1")
    ordered = sorted(set(groups), key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())
    count = min(len(ordered) - 1, max(1, round(len(ordered) * fraction)))
    return {group: "val" if i < count else "train" for i, group in enumerate(ordered)}


def probe_video(path: Path) -> dict:
    import av
    with av.open(str(path), options={"threads": "1"}) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        fps = float(stream.average_rate or 0)
        duration = float(stream.duration * stream.time_base) if stream.duration is not None else float(container.duration or 0) / av.time_base
        if not math.isfinite(fps) or fps <= 0 or not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid video timebase: {path}")
        return {"fps": fps, "frame_count": stream.frames, "duration_s": duration}


def validate_manifest(manifest: dict, dataset_root: Path | None = None) -> dict:
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("training_ready") is not True:
        raise ValueError("Manifest is not train-ready; run preparation with its recorded review sidecar")
    if manifest.get("label_policy") != LABEL_POLICY:
        raise ValueError("Unsupported label policy")
    policy = manifest["window_policy"]
    if policy["negative_safety_gap_s"] < 1.0 or policy["positive_start_after_onset_s"] < 0.5 or policy["positive_end_after_onset_s"] > 3.0:
        raise ValueError("Window policy exceeds the frozen safety limits")
    group_splits, source_splits, camera_splits = {}, {}, {}
    reserved_sources = set(manifest["reserved_evaluation_originals"])
    reserved_cameras = set(manifest.get("reserved_evaluation_camera_groups", []))
    seen, counts = set(), Counter()
    for row in manifest["windows"]:
        name = row["relative_path"]
        if Path(name).name != name or name in {"", ".", ".."}:
            raise ValueError(f"Unsafe/nonportable relative path: {name}")
        if row["window_id"] in seen:
            raise ValueError("Repeated window_id")
        seen.add(row["window_id"])
        if row["split"] not in {"train", "val"} or row["label"] not in (0, 1):
            raise ValueError("Only binary train/val windows are permitted")
        for key, mapping in (("group_id", group_splits), ("canonical_source", source_splits), ("camera_group", camera_splits)):
            value = row[key]
            if not value or mapping.setdefault(value, row["split"]) != row["split"]:
                raise ValueError(f"{key} crosses train/val: {value}")
        if reserved_sources.intersection({row["canonical_source"], row.get("original_id_inferred")}):
            raise ValueError("Evaluation original leaked into training/validation")
        if unresolved_source(row["canonical_source"]):
            raise ValueError("Unresolved training alias has no canonical original source")
        if row["camera_group"] in reserved_cameras:
            raise ValueError("Evaluation camera leaked into training/validation")
        start, end, onset, duration = (float(row[k]) for k in ("start_s", "end_s", "onset_s", "duration_s"))
        if not all(math.isfinite(x) for x in (start, end, onset, duration)) or not 0 <= start < end < duration:
            raise ValueError("Window falls outside original duration")
        if abs(end - start - policy["window_length_s"]) > 2e-6:
            raise ValueError("Window length disagrees with frozen policy")
        if row["label"] == 0 and end > onset - policy["negative_safety_gap_s"] + 1e-6:
            raise ValueError("Negative window crosses pre-onset exclusion gap")
        if row["label"] == 1 and (start < onset + 0.5 - 1e-6 or end > onset + 3.0 + 1e-6):
            raise ValueError("Positive window is outside bounded incident support")
        if dataset_root is not None:
            path = dataset_root / name
            if not path.is_file() or path.stat().st_size != row["video_size_bytes"]:
                raise ValueError(f"Missing/changed original video: {path}")
        counts[f"{row['split']}_{row['label']}"] += 1
    if any(counts[f"{split}_{label}"] == 0 for split in ("train", "val") for label in (0, 1)):
        raise ValueError("Both classes must be present in train and validation")
    return {"window_counts": dict(counts), "groups": len(group_splits), "sources": len(source_splits), "cameras": len(camera_splits)}


def prepare(args) -> dict:
    with args.metadata.open(encoding="utf-8") as stream:
        metadata = {Path(r["path"]).name: r for r in csv.DictReader(stream)}
    with args.candidates.open(encoding="utf-8") as stream:
        candidates = list(csv.DictReader(stream))
    leakage = load_json(args.leakage_map)
    review = load_json(args.review)
    provenance = review.get("provenance", {})
    if provenance.get("label_policy") != LABEL_POLICY or not truth(provenance.get("evaluation_originals_reserved")):
        raise ValueError("Review must explicitly record weak_supervision_v1 and evaluation_originals_reserved:true")
    if not provenance.get("review_method") or not provenance.get("camera_grouping_method"):
        raise ValueError("Review must name its review_method and camera_grouping_method")
    # An automated review is supported without claiming human verification.
    if "human_reviewed" not in provenance:
        raise ValueError("Review must explicitly record whether it was human_reviewed")
    protected = set(provenance.get("evaluation_aliases_protected", [])) | set(provenance.get("evaluation_alias_protection", {}))
    unresolved = {r["evaluation_id"] for r in leakage.get("evaluation_candidates_without_local_original_file", []) if not r.get("youtube_id")}
    if unresolved - protected:
        raise ValueError(f"No explicit protection for unknown evaluation aliases: {sorted(unresolved - protected)}")
    reviews = review.get("files", {})
    reserved_sources = set(leakage["reserved_evaluation_youtube_ids"])
    reserved_cameras = set(leakage.get("evaluation_camera_groups", {})) | set(provenance.get("reserved_evaluation_camera_groups", []))
    for evaluation in leakage.get("evaluation_mapping", []):
        evreview = reviews.get(evaluation["upstream_filename_stem"] + ".mp4", {})
        if evreview.get("camera_group"):
            reserved_cameras.add(evreview["camera_group"])
        if evreview.get("canonical_source"):
            reserved_sources.add(evreview["canonical_source"])
    components = Components()
    for row in candidates:
        name, inferred = row["filename"], row["original_id_inferred"]
        record = reviews.get(name, {})
        anchor = "file:" + name
        for kind, value in (("source", inferred), ("source", record.get("canonical_source")), ("camera", record.get("camera_group"))):
            if value:
                components.union(anchor, kind + ":" + value)
    members, blocked = defaultdict(list), defaultdict(set)
    for row in candidates:
        name = row["filename"]
        record = reviews.get(name, {})
        group = components.find("file:" + name)
        members[group].append((row, record))
        if truth(row.get("excluded_evaluation_source")) or row["original_id_inferred"] in reserved_sources or record.get("canonical_source") in reserved_sources or record.get("camera_group") in reserved_cameras:
            blocked[group].add("evaluation_source_or_camera")
        if truth(record.get("exclude")):
            blocked[group].add(record.get("exclusion_reason") or "review_exclusion")
    windows, skipped = [], Counter()
    for group, records in sorted(members.items()):
        if blocked[group]:
            skipped["excluded_source_camera_component"] += len(records)
            continue
        for row, record in records:
            name = row["filename"]
            if not truth(row.get(PROTOCOLS[args.protocol])):
                skipped["outside_selected_protocol"] += 1
                continue
            required = ("canonical_source", "camera_group", "timing_verified", "pre_onset_normal_policy_applied", "incident_window_policy_applied")
            if not all(record.get(k) for k in required) or not all(truth(record[k]) for k in required[2:]):
                skipped["missing_explicit_source_timing_or_label_policy"] += 1
                continue
            if unresolved_source(record["canonical_source"]):
                skipped["unresolved_training_source_alias"] += 1
                continue
            official = metadata.get(name)
            if official is None or Path(official["path"]).as_posix() != row["official_path"]:
                raise ValueError(f"Official metadata correspondence changed: {name}")
            onset, duration = float(official["accident_time"]), float(official["duration"])
            if abs(onset - float(row["official_accident_time_s"])) > 1e-6:
                raise ValueError(f"Candidate onset differs from official metadata: {name}")
            path = args.dataset_root / name
            if not path.is_file():
                raise ValueError(f"Missing original: {path}")
            actual = probe_video(path)
            if abs(actual["duration_s"] - duration) > max(0.25, 2 / actual["fps"]):
                skipped["timebase_duration_mismatch"] += 1
                continue
            duration = min(duration, actual["duration_s"])
            proposed = make_windows(onset, duration, args.window_length, args.safety_gap, args.windows_per_class)
            if {w["label"] for w in proposed} != {0, 1}:
                skipped["no_safe_examples_of_both_classes"] += 1
                continue
            group_id = hashlib.sha256(group.encode()).hexdigest()[:20]
            for i, window in enumerate(proposed):
                windows.append({**window, "window_id": f"{Path(name).stem}:{i}", "relative_path": name,
                                "canonical_source": record["canonical_source"], "original_id_inferred": row["original_id_inferred"],
                                "camera_group": record["camera_group"], "group_id": group_id, "onset_s": onset,
                                "duration_s": duration, "video_size_bytes": path.stat().st_size,
                                "video_fps": actual["fps"], "official_split_in_distribution": official["split_in_distribution"],
                                "official_split_geo_aware": official["split_geo_aware"], "official_accident_type": official["type"]})
    assignment = split_groups(sorted({w["group_id"] for w in windows}), args.validation_fraction, args.seed)
    for window in windows:
        window["split"] = assignment[window["group_id"]]
    manifest = {"schema_version": SCHEMA_VERSION, "training_ready": True, "label_policy": LABEL_POLICY,
                "protocol": args.protocol, "official_benchmark_result_claimed": False,
                "dataset_root_hint": str(args.dataset_root), "seed": args.seed,
                "review_provenance": provenance, "reserved_evaluation_originals": sorted(reserved_sources),
                "reserved_evaluation_camera_groups": sorted(reserved_cameras),
                "window_policy": {"window_length_s": args.window_length, "negative_safety_gap_s": args.safety_gap,
                                  "positive_start_after_onset_s": 0.5, "positive_end_after_onset_s": 3.0,
                                  "maximum_windows_per_class_per_video": args.windows_per_class,
                                  "labels_are_weak_supervision": True, "event_end_is_not_inferred": True},
                "input_sha256": {"metadata": sha256_file(args.metadata), "candidates": sha256_file(args.candidates),
                                 "leakage_map": sha256_file(args.leakage_map), "review": sha256_file(args.review)},
                "excluded_video_counts": dict(skipped), "windows": windows}
    manifest["summary"] = validate_manifest(manifest, args.dataset_root)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", type=Path, help="Validate an existing manifest and exit")
    for flag in ("candidates", "metadata", "leakage-map", "review", "dataset-root", "output"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--protocol", choices=PROTOCOLS, default="custom_44_video_holdout")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--window-length", type=float, default=1.0)
    parser.add_argument("--safety-gap", type=float, default=1.0)
    parser.add_argument("--windows-per-class", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.validate:
            print(json.dumps(validate_manifest(load_json(args.validate), args.dataset_root), indent=2))
            return 0
        missing = [k for k in ("candidates", "metadata", "leakage_map", "review", "dataset_root") if getattr(args, k) is None]
        if missing or not (args.output or args.dry_run):
            parser.error("Required: --candidates --metadata --leakage-map --review --dataset-root and --output (or --dry-run)")
        manifest = prepare(args)
        if not args.dry_run:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.output.with_suffix(args.output.suffix + ".tmp")
            temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temporary.replace(args.output)
        print(json.dumps({"training_ready": True, "protocol": args.protocol, "summary": manifest["summary"],
                          "excluded_video_counts": manifest["excluded_video_counts"], "output": str(args.output) if not args.dry_run else None}, indent=2))
        return 0
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"Preparation refused: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
