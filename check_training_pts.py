"""Scan every original PTS once to check frozen classifier windows on CPU."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict, Counter
from pathlib import Path
from datetime import datetime, timezone
import argparse
import bisect
import hashlib
import json
import math
import os


def inspect_source(job):
    import av
    root, name, windows, count = job
    timestamps = []
    with av.open(str(Path(root) / name), options={"threads": "1"}) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        stream.thread_type = "NONE"
        origin = float((stream.start_time or 0) * stream.time_base)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            value = float(frame.pts * frame.time_base) - origin
            if not math.isfinite(value) or (timestamps and value < timestamps[-1] - 1e-6):
                raise ValueError("Invalid/nonmonotonic PTS: " + name)
            timestamps.append(value)
    rows = []
    for row in windows:
        start, end = row["start_s"], row["end_s"]
        targets = [start + (i + 1) * (end - start) / count - 1e-5 for i in range(count)]
        actual = []
        for target in targets:
            index = bisect.bisect_right(timestamps, target + 1e-8) - 1
            value = timestamps[index] if index >= 0 else None
            actual.append(value if value is not None and start - 1e-6 <= value < end else None)
        valid = sum(value is not None for value in actual)
        if valid != count:
            rows.append({"window_id": row["window_id"], "relative_path": name,
                         "start_s": start, "end_s": end, "targets": targets,
                         "actual_pts": actual, "valid_samples": valid})
    return {"file": name, "decoded_frames": len(timestamps), "windows": len(windows), "missing": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--frames-per-window", type=int, default=4)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if not 1 <= args.workers <= 16 or args.frames_per_window < 1:
        parser.error("Use 1..16 CPU decoders and positive sample count")
    manifest = json.loads(args.manifest.read_text())
    grouped = defaultdict(list)
    for row in manifest["windows"]:
        grouped[row["relative_path"]].append(row)
    results, failures = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(inspect_source, (str(args.dataset_root), name, rows, args.frames_per_window)): name
                   for name, rows in grouped.items()}
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append({"file": futures[future], "error": str(exc)})
            if (len(results) + len(failures)) % 100 == 0:
                print(json.dumps({"checked": len(results), "total": len(grouped), "failed": len(failures)}), flush=True)
    missing = [row for result in results for row in result["missing"]]
    result = {"checked_utc": datetime.now(timezone.utc).isoformat(), "cpu_only": True,
              "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "sources": len(grouped), "sources_checked": len(results),
              "windows": len(manifest["windows"]),
              "frames_decoded": sum(r["decoded_frames"] for r in results),
              "partial_missing_windows": [r for r in missing if r["valid_samples"] > 0],
              "all_missing_windows": [r for r in missing if r["valid_samples"] == 0],
              "failures": failures}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: len(v) if isinstance(v, list) else v for k, v in result.items()}, indent=2), flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
