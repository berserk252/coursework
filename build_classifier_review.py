"""Bounded, automated source/camera screening for weak ACCIDENT labels.

Only three tiny source-time thumbnails are retained per video. This is an
automated screen, never a human visual review or a proof of physical camera ID.
No accident event annotation from the evaluation set is read.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import cv2
import numpy as np

VERSION = "three_source_time_frames_v1"
LIMITS = {"workers_max": 2, "decoder_threads": 1, "thumbnail_size": [128, 72],
          "descriptor_size": [96, 64], "samples": 3, "end_margin_s": .3,
          "crop_header_fraction": .08, "crop_bottom_fraction": .12,
          "crop_side_fraction": .025, "black_bar_max_fraction": .20,
          "timing_duration_tolerance_s": .2,
          "camera_phash_max": 16, "camera_dhash_max": 16,
          "camera_layout_cosine_min": .94, "camera_edge_cosine_min": .87,
          "camera_temporal_consistency_min": .72,
          "evaluation_guard_phash_max": 22, "evaluation_guard_dhash_max": 22,
          "evaluation_guard_layout_cosine_min": .88,
          "evaluation_guard_edge_cosine_min": .78,
          "duplicate_all_frame_phash_max": 5, "duplicate_all_frame_dhash_max": 5,
          "duplicate_all_frame_mae_max": 5., "descriptor_min_gray_std": 8.,
          "descriptor_min_edge_mean": 2.5, "per_source_timeout_s": 45}


def truth(value):
    return value is True or str(value).lower() == "true"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def source_id(filename):
    stem = Path(filename).stem
    match = re.fullmatch(r"([A-Za-z0-9_-]{11})_\d+", stem)
    return "youtube:" + match.group(1) if match else "unresolved_alias:" + stem


def canonical_candidate_source(inferred):
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", inferred):
        return "youtube:" + inferred
    return inferred if inferred.startswith("unresolved_alias:") else "unresolved_alias:" + inferred


def crop_samples(samples):
    """Remove common dark letterboxing, then fixed overlay margins."""
    median = np.median(samples, axis=0).astype(np.uint8)
    height, width = median.shape
    dark = median < 20
    bounds = [0, height, 0, width]
    for axis, count, low, high in [(1, height, 0, 1), (0, width, 2, 3)]:
        rows = dark.mean(axis=axis) > .97
        limit = max(1, int(count * LIMITS["black_bar_max_fraction"]))
        while bounds[low] < limit and rows[bounds[low]]:
            bounds[low] += 1
        while count - bounds[high] < limit and rows[bounds[high] - 1]:
            bounds[high] -= 1
    y0, y1, x0, x1 = bounds
    h, w = y1 - y0, x1 - x0
    y0 += round(h * LIMITS["crop_header_fraction"])
    y1 -= round(h * LIMITS["crop_bottom_fraction"])
    x0 += round(w * LIMITS["crop_side_fraction"])
    x1 -= round(w * LIMITS["crop_side_fraction"])
    cropped = np.stack([cv2.resize(frame[y0:y1, x0:x1], (96, 64),
                                  interpolation=cv2.INTER_AREA) for frame in samples])
    return cropped, [x0, y0, x1, y1]


def bit_hash(bits):
    result = 0
    for bit in bits.reshape(-1):
        result = (result << 1) | int(bit)
    return f"{result:016x}"


def hashes(image):
    reduced = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(reduced)[:8, :8]
    phash = bit_hash(low > np.median(low.reshape(-1)[1:]))
    small = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    dhash = bit_hash(small[:, 1:] > small[:, :-1])
    return phash, dhash


def normalized(vector):
    vector = vector.astype(np.float32).reshape(-1)
    vector -= vector.mean()
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def descriptor(image):
    blurred = cv2.GaussianBlur(image, (5, 5), 0).astype(np.float32)
    gx, gy = cv2.Sobel(blurred, cv2.CV_32F, 1, 0), cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
    magnitude = cv2.magnitude(gx, gy)
    layout = normalized(cv2.resize(blurred, (16, 12), interpolation=cv2.INTER_AREA))
    edge = normalized(cv2.resize(magnitude, (16, 12), interpolation=cv2.INTER_AREA))
    return layout, edge, float(magnitude.mean())


def describe(samples):
    cropped, box = crop_samples(samples)
    static = np.median(cropped, axis=0).astype(np.uint8)
    layout, edge, edge_mean = descriptor(static)
    consistency = min(float(descriptor(f)[0] @ layout) for f in cropped)
    frame_hashes = [dict(zip(("phash", "dhash"), hashes(frame))) for frame in cropped]
    phash, dhash = hashes(static)
    return cropped, {"crop_xyxy_thumbnail_px": box, "static_phash": phash,
                     "static_dhash": dhash, "frame_hashes": frame_hashes,
                     "layout": layout.tolist(), "edges": edge.tolist(),
                     "gray_std": float(static.std()), "edge_mean": edge_mean,
                     "temporal_consistency": consistency,
                     "descriptor_usable": bool(static.std() >= LIMITS["descriptor_min_gray_std"]
                         and edge_mean >= LIMITS["descriptor_min_edge_mean"])}


def ffmpeg_samples(path):
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "format=duration:stream=duration,avg_frame_rate,r_frame_rate,nb_frames,width,height",
        "-of", "json", str(path)], capture_output=True, check=True, timeout=15)
    metadata = json.loads(probe.stdout)
    stream = metadata["streams"][0]
    duration = float(metadata.get("format", {}).get("duration") or stream["duration"])
    times = [0., duration / 2, max(0., duration - LIMITS["end_margin_s"])]
    images = []
    for target in times:
        decoded = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-ss", str(target),
            "-i", str(path), "-an", "-sn", "-dn", "-frames:v", "1", "-vf", "scale=128:72",
            "-threads", "1", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
            capture_output=True, check=True, timeout=15)
        images.append(np.frombuffer(decoded.stdout, np.uint8).reshape(72, 128).copy())
    return np.stack(images), {"duration_s": duration, "duration_method": "ffprobe_format_or_stream_header",
        "requested_sample_times_s": times, "decoder": "ffmpeg_single_thread_fallback",
        "metadata": metadata}


def pyav_samples(path):
    import av
    started = time.monotonic()
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        duration = float(container.duration / av.time_base) if container.duration else float(stream.duration * stream.time_base)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("invalid header duration")
        times = [0., duration / 2, max(0., duration - LIMITS["end_margin_s"])]
        images, observed = [], []
        start_s = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.
        for target in times:
            container.seek(int((target + start_s) / stream.time_base), stream=stream,
                           backward=True, any_frame=False)
            image, timestamp = None, None
            for frame in container.decode(stream):
                if time.monotonic() - started > LIMITS["per_source_timeout_s"]:
                    raise TimeoutError("bounded thumbnail decoding exceeded time limit")
                if frame.pts is None:
                    continue
                timestamp = float(frame.pts * stream.time_base) - start_s
                if timestamp + 1e-6 >= target:
                    image = frame.reformat(width=128, height=72, format="gray").to_ndarray()
                    break
            if image is None:
                raise ValueError(f"no frame at source time {target}")
            images.append(image)
            observed.append(timestamp)
        return np.stack(images), {"duration_s": duration,
            "duration_method": "libavformat_container_header_timebase",
            "stream_duration_s": float(stream.duration * stream.time_base) if stream.duration else None,
            "requested_sample_times_s": times, "observed_sample_times_s": observed,
            "stream_start_s": start_s, "decoder": "pyav_single_thread",
            "metadata": {"width": stream.width, "height": stream.height,
                         "average_rate_diagnostic_only": str(stream.average_rate),
                         "frames_header_diagnostic_only": stream.frames}}


def fingerprint(task):
    path, cache_dir = Path(task["path"]), Path(task["cache"])
    cv2.setNumThreads(1)
    stat = path.stat()
    identity = dict(version=VERSION, limits=LIMITS, path=str(path.resolve()),
                    bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = cache_dir / (key + ".json")
    tiny = cache_dir / (key + ".npz")
    if cache.is_file() and tiny.is_file():
        record = json.loads(cache.read_text())
        record["cached"] = True
        return dict(task, fingerprint=record)
    started = time.monotonic()
    try:
        try:
            samples, timing = pyav_samples(path)
        except Exception as first_error:
            samples, timing = ffmpeg_samples(path)
            timing["pyav_fallback_reason"] = str(first_error)[:300]
        cropped, features = describe(samples)
        record = dict(identity, **timing, **features, status="complete",
                      wall_s=round(time.monotonic() - started, 4), tiny_samples=str(tiny))
        np.savez_compressed(tiny, samples=cropped)
        atomic_json(cache, record)
        return dict(task, fingerprint=record)
    except Exception as exc:
        return dict(task, fingerprint=dict(identity, status="failed", error=str(exc),
                    wall_s=round(time.monotonic() - started, 4)))


class Components:
    def __init__(self, size):
        self.parent = list(range(size))

    def root(self, index):
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def hamming(a, b):
    return (int(a, 16) ^ int(b, 16)).bit_count()


def score_pair(a, b):
    return {"phash_distance": hamming(a["static_phash"], b["static_phash"]),
            "dhash_distance": hamming(a["static_dhash"], b["static_dhash"]),
            "layout_cosine": float(np.array(a["layout"]) @ np.array(b["layout"])),
            "edge_cosine": float(np.array(a["edges"]) @ np.array(b["edges"]))}


def camera_match(score, guard=False):
    prefix = "evaluation_guard_" if guard else "camera_"
    return (score["phash_distance"] <= LIMITS[prefix + "phash_max"]
        and score["dhash_distance"] <= LIMITS[prefix + "dhash_max"]
        and score["layout_cosine"] >= LIMITS[prefix + "layout_cosine_min"]
        and score["edge_cosine"] >= LIMITS[prefix + "edge_cosine_min"])


def pair_groups(records):
    """Deterministic components; evaluation guard edges are deliberately broader."""
    components = Components(len(records))
    joins = []
    known = {}
    for i, item in enumerate(records):
        original = item["canonical_source"]
        if original in known:
            components.join(i, known[original])
            joins.append({"a": records[known[original]]["key"], "b": item["key"],
                          "method": "same_canonical_source", "source": original})
        else:
            known[original] = i
    alias_nearest = []
    visual_checked = 0
    # Compact descriptor matrices occupy about 14 MB at 1,304 inputs. Images
    # stay in the on-disk three-thumbnail cache; avoid per-pair array creation.
    layouts = np.asarray([item["fingerprint"].get("layout", [0.] * 192)
                          for item in records], dtype=np.float32)
    edges = np.asarray([item["fingerprint"].get("edges", [0.] * 192)
                        for item in records], dtype=np.float32)
    layout_scores, edge_scores = layouts @ layouts.T, edges @ edges.T
    phashes = [int(item["fingerprint"].get("static_phash", "0"), 16) for item in records]
    dhashes = [int(item["fingerprint"].get("static_dhash", "0"), 16) for item in records]
    for i, left in enumerate(records):
        a = left["fingerprint"]
        if a["status"] != "complete":
            continue
        for j in range(i):
            right = records[j]
            b = right["fingerprint"]
            if b["status"] != "complete":
                continue
            visual_checked += 1
            score = dict(phash_distance=(phashes[i] ^ phashes[j]).bit_count(),
                         dhash_distance=(dhashes[i] ^ dhashes[j]).bit_count(),
                         layout_cosine=float(layout_scores[i, j]),
                         edge_cosine=float(edge_scores[i, j]))
            if left.get("evaluation_id") == "video147" and right["kind"] == "candidate":
                alias_nearest.append(dict(filename=right["filename"], **score))
            elif right.get("evaluation_id") == "video147" and left["kind"] == "candidate":
                alias_nearest.append(dict(filename=left["filename"], **score))
            good = a["descriptor_usable"] and b["descriptor_usable"]
            stable = min(a["temporal_consistency"], b["temporal_consistency"]) >= LIMITS["camera_temporal_consistency_min"]
            guard = left["kind"] == "evaluation" or right["kind"] == "evaluation"
            method = None
            if good and stable and camera_match(score):
                method = "static_scene_camera_similarity"
            elif good and camera_match(score, guard=True) and guard:
                method = "broader_evaluation_camera_reservation"
            # Three-frame visual duplicate checks are independent of staticity.
            if score["phash_distance"] <= 12 and score["dhash_distance"] <= 12:
                frame_p = [hamming(x["phash"], y["phash"]) for x, y in zip(a["frame_hashes"], b["frame_hashes"])]
                frame_d = [hamming(x["dhash"], y["dhash"]) for x, y in zip(a["frame_hashes"], b["frame_hashes"])]
                if max(frame_p) <= LIMITS["duplicate_all_frame_phash_max"] and max(frame_d) <= LIMITS["duplicate_all_frame_dhash_max"]:
                    with np.load(a["tiny_samples"]) as aa, np.load(b["tiny_samples"]) as bb:
                        exact = bool(np.array_equal(aa["samples"], bb["samples"]))
                        mae = np.abs(aa["samples"].astype(float) - bb["samples"].astype(float)).mean(axis=(1, 2)).tolist()
                    score.update(frame_phash_distances=frame_p, frame_dhash_distances=frame_d,
                                 frame_mae_gray=mae, three_sample_pixels_identical=exact)
                    if good and max(mae) <= LIMITS["duplicate_all_frame_mae_max"]:
                        method = "three_sample_exact_pixels" if exact else "three_sample_near_visual_duplicate"
            if method:
                components.join(i, j)
                joins.append({"a": left["key"], "b": right["key"], "method": method, "scores": score})
    alias_nearest.sort(key=lambda x: (-x["layout_cosine"], x["phash_distance"], x["filename"]))
    return components, joins, visual_checked, alias_nearest


def timing_policy(row, fingerprint_record):
    reasons = []
    if fingerprint_record["status"] != "complete":
        return False, ["fingerprint_or_timing_probe_failed"], {}
    actual = fingerprint_record["duration_s"]
    try:
        onset, official_duration = float(row["official_accident_time_s"]), float(row["official_duration_s"])
        finite = all(math.isfinite(x) for x in (onset, official_duration, actual))
    except (KeyError, TypeError, ValueError):
        return False, ["missing_or_nonfinite_official_timing"], {}
    if not finite:
        return False, ["missing_or_nonfinite_official_timing"], {}
    if not 0 <= onset < actual:
        reasons.append("official_onset_outside_actual_header_duration")
    delta = abs(actual - official_duration)
    if delta > LIMITS["timing_duration_tolerance_s"]:
        reasons.append("official_vs_actual_duration_difference_exceeds_0.2s")
    return not reasons, reasons, {"actual_header_duration_s": actual, "official_duration_s": official_duration,
        "official_onset_s": onset, "absolute_duration_difference_s": delta,
        "onset_frame_column_used": False, "nominal_fps_used_for_timing": False}


def build(args):
    started = time.monotonic()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "fingerprint_cache"
    cache.mkdir(exist_ok=True)
    rows = list(csv.DictReader(args.candidates.open(encoding="utf-8")))
    candidates = [r for r in rows if truth(r["candidate_custom_grouped_split_after_known_holdout_filter"])]
    manifest = json.loads(args.evaluation_manifest.read_text())
    choice = json.loads(args.dataset_choice.read_text())
    tasks = []
    for row in candidates:
        tasks.append(dict(key="candidate:" + row["filename"], filename=row["filename"],
            path=row["local_path"], kind="candidate", canonical_source=canonical_candidate_source(row["original_id_inferred"]), cache=str(cache)))
    for item in manifest["videos"]:
        original = item.get("original_source") or item["source"]
        tasks.append(dict(key="evaluation:" + item["id"], filename=item["filename"], evaluation_id=item["id"],
            path=item["source"], kind="evaluation", canonical_source=source_id(original), cache=str(cache)))
    if args.limit:
        tasks = tasks[:args.limit]
    atomic_json(output / "run_status.json", dict(status="fingerprinting", total=len(tasks), completed=0,
                                               started_utc=datetime.now(timezone.utc).isoformat(), limits=LIMITS))
    records_by_key = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(fingerprint, task): task for task in tasks}
        for future in as_completed(futures):
            record = future.result()
            records_by_key[record["key"]] = record
            count = len(records_by_key)
            if count % 25 == 0 or count == len(tasks):
                progress = dict(status="fingerprinting", total=len(tasks), completed=count,
                    elapsed_s=round(time.monotonic() - started, 2),
                    failed=sum(x["fingerprint"]["status"] != "complete" for x in records_by_key.values()))
                print(json.dumps(progress), flush=True)
                atomic_json(output / "run_status.json", progress)
    records = [records_by_key[t["key"]] for t in tasks]
    atomic_json(output / "fingerprints.json", records)
    if args.limit:
        return
    components, joins, pairs, alias_nearest = pair_groups(records)
    groups = {}
    for i, item in enumerate(records):
        groups.setdefault(components.root(i), []).append(item)
    group_names = {root: "auto_camera_" + hashlib.sha256("\n".join(sorted(x["key"] for x in members)).encode()).hexdigest()[:16]
                   for root, members in groups.items()}
    reserved = {root for root, members in groups.items() if any(x["kind"] == "evaluation" for x in members)}
    failed_evaluations = [x["evaluation_id"] for x in records if x["kind"] == "evaluation" and x["fingerprint"]["status"] != "complete"]
    files, exclusions = {}, []
    row_by_file = {row["filename"]: row for row in candidates}
    for i, item in enumerate(records):
        root = components.root(i)
        reasons = []
        timing = {}
        verified = item["fingerprint"]["status"] == "complete"
        if item["kind"] == "candidate":
            verified, reasons, timing = timing_policy(row_by_file[item["filename"]], item["fingerprint"])
            if item["canonical_source"].startswith("unresolved_alias:"):
                reasons.append("unresolved_training_source_alias")
            if root in reserved:
                reasons.append("source_or_visual_camera_component_touches_evaluation")
            if failed_evaluations:
                reasons.append("incomplete_evaluation_alias_screen")
        else:
            reasons.append("evaluation_video_reserved")
        files[item["filename"]] = dict(canonical_source=item["canonical_source"], camera_group=group_names[root],
            exclude=bool(reasons), exclusion_reason=";".join(reasons), timing_verified=verified,
            pre_onset_normal_policy_applied=True, incident_window_policy_applied=True,
            human_reviewed=False, label_policy="weak_supervision_v1", timing_evidence=timing,
            fingerprint_status=item["fingerprint"]["status"])
        if reasons and item["kind"] == "candidate":
            exclusions.append(dict(filename=item["filename"], reasons=reasons))
    for row in rows:
        if truth(row["excluded_evaluation_source"]) and row["filename"] not in files:
            files[row["filename"]] = dict(canonical_source=canonical_candidate_source(row["original_id_inferred"]),
                camera_group="known_reserved_source_" + row["original_id_inferred"], exclude=True,
                exclusion_reason="known_evaluation_original_source_reserved_before_visual_screen", timing_verified=False,
                pre_onset_normal_policy_applied=True, incident_window_policy_applied=True, human_reviewed=False)
    alias_keys = {x["key"] for x in records if x.get("evaluation_id") == "video147"}
    alias_matches = [join for join in joins if join["a"] in alias_keys or join["b"] in alias_keys]
    limitations = [
        "Automated grouping is approximate; no human camera identity or semantic accident label review was performed.",
        "Three first/middle/end samples cannot prove whole-file visual identity or discover every edited alias.",
        "Median scene descriptors may miss moved/zoomed cameras, day/night changes and heavy occlusion.",
        "Conservative broader similarity to evaluation scenes reserves entire connected components, and may overexclude unrelated cameras.",
        "Fixed overlay crops suppress headers/clocks but can remove scene information; residual overlays can affect similarity.",
        "Official onset seconds are checked against container duration, never inferred from nominal FPS or official frame index.",
        "weak_supervision_v1 flags apply metadata-based pre-onset normal and bounded incident-window policies; they do not mean visually verified labels."]
    provenance = dict(review_method="automated_fingerprint_and_official_onset_policy", human_reviewed=False,
        label_policy="weak_supervision_v1", evaluation_originals_reserved=True,
        camera_grouping_method="connected_components_known_youtube_source_plus_three_sample_static_median_phash_dhash_edge_layout",
        created_utc=datetime.now(timezone.utc).isoformat(), version=VERSION, limits=LIMITS, limitations=limitations,
        evaluation_aliases_protected=["video147"], evaluation_alias_protection={"video147":dict(
            method="all_1260_candidates_screened_against_three_source_time_samples_with_broader_evaluation_reservation",
            screened_count=len(candidates), matches=alias_matches, nearest_candidates=alias_nearest[:20],
            human_alias_identity_confirmed=False, exhaustive_alias_identity_proven=False)},
        inputs={"candidates":str(args.candidates.resolve()), "candidates_sha256":digest(args.candidates),
            "evaluation_manifest":str(args.evaluation_manifest.resolve()), "evaluation_manifest_sha256":digest(args.evaluation_manifest),
            "dataset_choice":str(args.dataset_choice.resolve()), "dataset_choice_sha256":digest(args.dataset_choice)},
        known_evaluation_original_ids_reserved=choice["known_evaluation_original_ids_reserved"],
        implementation_sha256=digest(__file__),
        label_policy_definition=dict(label_source="official_ACCIDENT_onset_seconds_weak_supervision",
            window_length_s=1., negative_safety_gap_s=1., max_windows_per_class_per_video=2,
            negative_interval_rule="end <= onset_s - 1; start >= 0",
            negative_window_selection="first [0,1] and latest [onset-2,onset-1] when prefix permits",
            positive_support_offsets_s=[.5, 3.],
            default_positive_window_offsets_s=[[.5, 1.5], [1.5, 2.5]],
            require_positive_end_before_original_duration=True,
            sources_without_both_classes="discarded_by_training_preparer",
            visual_accident_or_normal_assertion=False),
        failed_evaluations=failed_evaluations, reserved_evaluation_camera_groups=sorted(group_names[r] for r in reserved))
    report = dict(schema_version=1, provenance=provenance, files=files,
        reserved_evaluation_camera_groups=provenance["reserved_evaluation_camera_groups"])
    atomic_json(output / "reviewed_sources.json", report)
    atomic_json(output / "join_evidence.json", dict(limits=LIMITS, checked_visual_pairs=pairs, joins=joins))
    atomic_json(output / "components.json", {group_names[root]:dict(reserved_for_evaluation=root in reserved,
        members=[dict(key=x["key"], filename=x["filename"], kind=x["kind"], canonical_source=x["canonical_source"]) for x in members])
        for root, members in groups.items()})
    eligible = [x for x in candidates if not files[x["filename"]]["exclude"]]
    summary = dict(status="complete", candidates_screened=len(candidates), evaluations_screened=len(manifest["videos"]),
        original_local_metadata_rows=len(rows),
        known_evaluation_original_files_excluded_before_visual_screen=sum(truth(x["excluded_evaluation_source"]) for x in rows),
        post_known_holdout_candidates=len(candidates),
        fingerprints_complete=sum(x["fingerprint"]["status"] == "complete" for x in records),
        fingerprint_cache_reused_count=sum(bool(x["fingerprint"].get("cached")) for x in records),
        original_fingerprint_task_wall_sum_s=round(sum(x["fingerprint"]["wall_s"] for x in records), 2),
        fingerprints_failed=[x["key"] for x in records if x["fingerprint"]["status"] != "complete"],
        visual_pairs_screened=pairs, component_count=len(groups), reserved_component_count=len(reserved),
        candidate_eligible=len(eligible), candidate_excluded=len(exclusions),
        review_retained_candidates=len(eligible),
        camera_reserved_candidates=sum("source_or_visual_camera_component_touches_evaluation" in files[x["filename"]]["exclusion_reason"] for x in candidates),
        unresolved_training_alias_excluded_candidates=sum("unresolved_training_source_alias" in files[x["filename"]]["exclusion_reason"] for x in candidates),
        timing_excluded_candidates=sum(not files[x["filename"]]["timing_verified"] for x in candidates),
        timing_verified_candidates=sum(files[x["filename"]]["timing_verified"] for x in candidates),
        direct_video147_matches=len(alias_matches), joins=len(joins), elapsed_s=round(time.monotonic() - started, 2),
        exhaustive_physical_camera_or_alias_identity_proven=False,
        review_sha256=digest(output / "reviewed_sources.json"), human_reviewed=False)
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "exclusions.json", exclusions)
    atomic_json(output / "run_status.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--dataset-choice", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--limit", type=int, default=0, help="benchmark only; never creates reviewed_sources.json")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    build(args)


if __name__ == "__main__":
    main()
