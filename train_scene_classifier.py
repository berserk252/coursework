#!/usr/bin/env python3
"""Single-GPU EfficientNet-B0 scene baseline with exact batch-cursor resume.

Four frames from a causal 1s window share a scene encoder; their logits are
averaged before binary loss. This baseline classifies short scene observations,
not accident mechanisms, and does not infer persistent post-accident duration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import signal
import time
from pathlib import Path

from prepare_scene_classifier import load_json, sha256_file, validate_manifest

ARCHITECTURE = "efficientnet_b0_causal_mean_logits_v1"
STOP_REQUESTED = False


def request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(f"Received signal {signum}; saving after the current batch", flush=True)


def configure_runtime(threads: int):
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(threads))
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")
    import torch
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def seed_everything(seed: int):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(weights: str, allow_download: bool = False):
    import torch
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
    selected = None
    if weights == "imagenet":
        selected = EfficientNet_B0_Weights.DEFAULT
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / selected.url.rsplit("/", 1)[-1]
        if not checkpoint.is_file() and not allow_download:
            raise ValueError(f"ImageNet weights are absent: {checkpoint}. Put weights in this cache, use --weights PATH/none, or explicitly --allow-weight-download on a networked host")
    model = efficientnet_b0(weights=selected)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 1)
    if weights not in {"none", "imagenet"}:
        # Explicit local files are trusted training inputs, never fetched remotely.
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        state = checkpoint.get("model", checkpoint)
        if "classifier.1.weight" in state and state["classifier.1.weight"].shape[0] == 1000:
            state.pop("classifier.1.weight")
            state.pop("classifier.1.bias")
            missing, unexpected = model.load_state_dict(state, strict=False)
            if set(missing) != {"classifier.1.weight", "classifier.1.bias"} or unexpected:
                raise ValueError("Local ImageNet weights do not match EfficientNet-B0")
        else:
            model.load_state_dict(state)
    return model


def read_causal_frames(path, start_s, end_s, count, allow_missing=False):
    """Read source PTS, selecting the last frame at/before every target time.

    The first target is inside the window so VFR frame spacing cannot silently
    import an earlier, out-of-window frame. Report actual selected timestamps.
    With allow_missing, genuinely unavailable targets are None; no future or
    out-of-window image substitutes for a missing observation.
    """
    import av
    if not 0 <= start_s < end_s or count < 1:
        raise ValueError("Invalid causal frame support")
    targets = [start_s + (i + 1) * (end_s - start_s) / count - 1e-5 for i in range(count)]
    frames, timestamps = [], []
    with av.open(str(path), options={"threads": "1"}) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        stream.thread_type = "NONE"
        origin = float((stream.start_time or 0) * stream.time_base)
        offset = max(0, math.floor((origin + start_s) / float(stream.time_base)))
        container.seek(offset, stream=stream, backward=True, any_frame=False)
        previous, previous_time = None, None
        target_index = 0

        def append_previous():
            if previous is None or previous_time < start_s - 1e-6:
                if not allow_missing:
                    raise RuntimeError(f"No source PTS inside {start_s:.3f}..{targets[target_index]:.3f}s in {path}")
                frames.append(None)
                timestamps.append(None)
                return
            frames.append(previous.to_image())
            timestamps.append(previous_time)

        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            current_time = float(frame.pts * frame.time_base) - origin
            if previous_time is not None and current_time < previous_time - 1e-6:
                raise RuntimeError(f"Nonmonotonic decoded PTS in {path}")
            while target_index < count and current_time > targets[target_index] + 1e-8:
                append_previous()
                target_index += 1
            if target_index == count:
                break
            previous, previous_time = frame, current_time
        while target_index < count:
            append_previous()
            target_index += 1
    if any(actual > target + 1e-7 or actual >= end_s for actual, target in zip(timestamps, targets)
           if actual is not None):
        raise RuntimeError(f"A future/out-of-window frame was selected from {path}")
    return frames, timestamps


class WindowDataset:
    def __init__(self, windows, dataset_root, frames_per_window=4, image_size=224, training=False, seed=0, epoch=0):
        self.windows = windows
        self.root = Path(dataset_root)
        self.frames = frames_per_window
        self.image_size = image_size
        self.training = training
        self.seed = seed
        self.epoch = epoch

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        import torch
        from PIL import ImageEnhance
        from torchvision.transforms import functional as TF
        row = self.windows[index]
        path = self.root / row["relative_path"]
        digest = hashlib.sha256(f"{self.seed}:{self.epoch}:{row['window_id']}".encode()).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        brightness = rng.uniform(0.9, 1.1) if self.training else 1.0
        contrast = rng.uniform(0.9, 1.1) if self.training else 1.0
        images = []
        pictures, actual_timestamps = read_causal_frames(path, row["start_s"], row["end_s"], self.frames,
                                                       allow_missing=True)
        if all(picture is None for picture in pictures):
            raise RuntimeError(f"Window has no observable causal frame: {row['window_id']} in {path}")
        for picture in pictures:
            if picture is None:
                # Explicit missing-observation marker, removed before the CNN.
                images.append(torch.full((3, self.image_size, self.image_size), float("nan")))
                continue
            # Resize the complete image; incidents near image edges survive.
            picture = TF.resize(picture, [self.image_size, self.image_size], antialias=True)
            if self.training:
                picture = ImageEnhance.Brightness(picture).enhance(brightness)
                picture = ImageEnhance.Contrast(picture).enhance(contrast)
            images.append(TF.normalize(TF.to_tensor(picture), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
        return torch.stack(images), torch.tensor(float(row["label"])), index


def window_logits(model, images):
    import torch
    batch, frames, channels, height, width = images.shape
    flattened = images.reshape(batch * frames, channels, height, width)
    observed = torch.isfinite(flattened).flatten(1).all(dim=1)
    if bool(observed.all()):
        # Preserve the existing arithmetic, batches and RNG use for every
        # fully observed input, including the prefix of a resumed checkpoint.
        return model(flattened).reshape(batch, frames).mean(dim=1)
    counts = observed.reshape(batch, frames).sum(dim=1)
    if bool((counts == 0).any()):
        raise RuntimeError("Classifier batch contains an entirely unobserved window")
    values = model(flattened[observed]).reshape(-1)
    logits = values.new_zeros(batch * frames)
    logits[observed] = values
    return logits.reshape(batch, frames).sum(dim=1) / counts.to(values.dtype)


def capture_rng_state():
    import numpy as np
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng_state(state):
    import numpy as np
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def save_checkpoint(path, model, optimizer, scaler, progress, contract):
    import torch
    payload = {"schema_version": 1, "architecture": ARCHITECTURE, "model": model.state_dict(),
               "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "progress": progress,
               "contract": contract, "rng_state": capture_rng_state()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def load_checkpoint(path, model, optimizer, scaler, contract, device, allow_legacy_pts_policy=False):
    import torch
    # Only resume checkpoints created in this user's output directory.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    stored_contract = payload.get("contract")
    migrated = (allow_legacy_pts_policy and isinstance(stored_contract, dict)
                and "sampling_policy" not in stored_contract
                and contract.get("sampling_policy") == "masked_missing_causal_targets_v2"
                and stored_contract == {k: v for k, v in contract.items() if k != "sampling_policy"})
    if (payload.get("schema_version") != 1 or payload.get("architecture") != ARCHITECTURE
            or (stored_contract != contract and not migrated)):
        raise ValueError("Resume contract differs (manifest, model, optimizer, batch, seed or input policy); use a new output directory")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    for state in optimizer.state.values():
        for name, value in state.items():
            if torch.is_tensor(value) and name != "step":
                state[name] = value.to(device)
    scaler.load_state_dict(payload["scaler"])
    restore_rng_state(payload["rng_state"])
    if migrated:
        payload["progress"].setdefault("input_policy_migrations", []).append({
            "from": "strict_causal_targets_v1", "to": contract["sampling_policy"],
            "optimizer_steps": payload["progress"]["optimizer_steps"],
            "reason": "Only previously undefined missing-PTS targets are masked; fully observed input path and all other contract fields remain unchanged."})
        print("Explicit legacy PTS-policy migration: preserving model/optimizer/RNG and next-batch cursor", flush=True)
    return payload["progress"]


def epoch_indices(count: int, seed: int, epoch: int, next_batch: int, batch_size: int):
    import torch
    generator = torch.Generator().manual_seed(seed + epoch)
    return torch.randperm(count, generator=generator).tolist()[next_batch * batch_size:]


def make_loader(dataset, indices, args):
    import torch
    # A private generator prevents DataLoader iterator construction from
    # perturbing model dropout RNG when a mid-epoch checkpoint is resumed.
    generator = torch.Generator().manual_seed(args.seed + dataset.epoch)
    options = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": args.device.startswith("cuda"),
               "generator": generator, "shuffle": False}
    if args.workers:
        options.update(prefetch_factor=1, persistent_workers=False)
    return torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices), **options)


def metric_summary(labels, probabilities):
    import numpy as np
    labels, probabilities = np.asarray(labels, dtype=int), np.asarray(probabilities, dtype=float)
    predicted = probabilities >= 0.5
    tp = int(((labels == 1) & predicted).sum())
    tn = int(((labels == 0) & ~predicted).sum())
    fp = int(((labels == 0) & predicted).sum())
    fn = int(((labels == 1) & ~predicted).sum())
    result = {"threshold": 0.5, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
              "accuracy": (tp + tn) / max(1, len(labels)), "precision": tp / max(1, tp + fp),
              "recall": tp / max(1, tp + fn), "f1": 2 * tp / max(1, 2 * tp + fp + fn)}
    positives, negatives = (labels == 1).sum(), (labels == 0).sum()
    if positives and negatives:
        # Mann-Whitney AUROC, with average ranks for ties, no sklearn dependency.
        order = np.argsort(probabilities, kind="stable")
        ranks = np.empty(len(labels), dtype=float)
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and probabilities[order[j]] == probabilities[order[i]]:
                j += 1
            ranks[order[i:j]] = (i + 1 + j) / 2
            i = j
        result["auroc"] = float((ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))
    return result


def write_json_atomic(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(args):
    global STOP_REQUESTED
    STOP_REQUESTED = False
    configure_runtime(args.threads)
    import torch
    manifest = load_json(args.manifest)
    summary = validate_manifest(manifest, args.dataset_root)
    if args.dry_run:
        print(json.dumps({"validated": True, "summary": summary, "architecture": ARCHITECTURE,
                          "frames_per_window": args.frames_per_window, "weights": args.weights,
                          "session_seconds": args.session_seconds, "resume": args.resume}, indent=2))
        return 0
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use the cluster GPU allocation (CPU only for explicit smoke checks)")
    seed_everything(args.seed)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    last = args.output / "last.pt"
    if args.resume == "auto":
        resume = last if last.is_file() else None
    elif args.resume == "none":
        resume = None
    else:
        resume = Path(args.resume)
        if not resume.is_file():
            raise ValueError(f"Resume checkpoint does not exist: {resume}")
    if resume is None and last.is_file():
        raise ValueError("Output already has last.pt; use --resume auto or a new output directory")
    contract = {"manifest_sha256": sha256_file(args.manifest), "architecture": ARCHITECTURE,
                "batch_size": args.batch_size, "frames_per_window": args.frames_per_window,
                "image_size": args.image_size, "seed": args.seed, "lr": args.lr,
                "weight_decay": args.weight_decay, "amp": args.amp, "optimizer": "AdamW", "class_weight": "train_only_pos_weight",
                "sampling_policy": "masked_missing_causal_targets_v2"}
    model = build_model("none" if resume else args.weights, args.allow_weight_download).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    amp_enabled = args.amp != "none" and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and args.amp == "fp16")
    train_rows = [w for w in manifest["windows"] if w["split"] == "train"]
    val_rows = [w for w in manifest["windows"] if w["split"] == "val"]
    positives = sum(w["label"] for w in train_rows)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(train_rows) - positives) / positives, device=device))
    progress = {"epoch": 0, "next_batch": 0, "optimizer_steps": 0, "best_val_loss": None, "history": [],
                "train_loss_sum": 0.0, "train_examples": 0}
    if resume:
        progress = load_checkpoint(resume, model, optimizer, scaler, contract, device,
                                   allow_legacy_pts_policy=args.allow_legacy_pts_policy)
        print(f"Resumed {resume}: epoch={progress['epoch']} next_batch={progress['next_batch']} optimizer_steps={progress['optimizer_steps']}", flush=True)
    write_json_atomic(args.output / "run_config.json", {"contract": contract, "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                                                       "manifest_summary": summary, "label_policy": manifest["label_policy"], "protocol": manifest["protocol"],
                                                       "review_provenance": manifest["review_provenance"], "torch_version": torch.__version__,
                                                       "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"})
    for signum in (signal.SIGTERM, signal.SIGINT, getattr(signal, "SIGUSR1", signal.SIGTERM)):
        signal.signal(signum, request_stop)
    started = time.monotonic()
    deadline = started + args.session_seconds - args.stop_margin_seconds

    def should_stop():
        return STOP_REQUESTED or time.monotonic() >= deadline or (args.max_steps is not None and progress["optimizer_steps"] >= args.max_steps)

    def save_last(status):
        save_checkpoint(last, model, optimizer, scaler, progress, contract)
        write_json_atomic(args.output / "status.json", {"status": status, "epoch": progress["epoch"], "next_batch": progress["next_batch"],
                                                       "optimizer_steps": progress["optimizer_steps"], "session_elapsed_s": time.monotonic() - started})

    train_dataset = WindowDataset(train_rows, args.dataset_root, args.frames_per_window, args.image_size, True, args.seed)
    val_dataset = WindowDataset(val_rows, args.dataset_root, args.frames_per_window, args.image_size, False, args.seed)
    try:
        while progress["epoch"] < args.epochs:
            if should_stop():
                save_last("checkpointed_session_stop")
                return 0
            epoch = progress["epoch"]
            train_dataset.epoch = epoch
            indices = epoch_indices(len(train_rows), args.seed, epoch, progress["next_batch"], args.batch_size)
            model.train()
            for images, labels, _ in make_loader(train_dataset, indices, args):
                if should_stop():
                    save_last("checkpointed_session_stop")
                    return 0
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    logits = window_logits(model, images)
                    loss = criterion(logits, labels)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss; checkpoint preserved for diagnosis")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=not scaler.is_enabled())
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                progress["next_batch"] += 1
                # FP16 overflow consumes this batch but skips its optimizer
                # update. The scaler and cursor both remain resumable.
                if scaler.get_scale() >= previous_scale:
                    progress["optimizer_steps"] += 1
                progress["train_loss_sum"] += float(loss.detach()) * len(labels)
                progress["train_examples"] += len(labels)
                if progress["optimizer_steps"] % args.checkpoint_every_steps == 0 or should_stop():
                    save_last("running")
                if progress["optimizer_steps"] % args.log_every_steps == 0:
                    print(json.dumps({"epoch": epoch, "step": progress["optimizer_steps"], "train_loss": float(loss.detach())}), flush=True)
            if should_stop():
                save_last("checkpointed_session_stop")
                return 0
            model.eval()
            probabilities, labels_all, prediction_rows = [], [], []
            val_loss_sum = 0.0
            # Partial validation is discarded on interruption; no optimizer
            # step is repeated and the same frozen validation set is recomputed.
            with torch.inference_mode():
                for images, labels, indices in make_loader(val_dataset, list(range(len(val_rows))), args):
                    if should_stop():
                        save_last("checkpointed_session_stop")
                        return 0
                    images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        logits = window_logits(model, images)
                        loss = criterion(logits, labels)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite validation loss; checkpoint preserved for diagnosis")
                    scores = logits.float().sigmoid().cpu().tolist()
                    truth = labels.cpu().tolist()
                    probabilities.extend(scores)
                    labels_all.extend(truth)
                    val_loss_sum += float(loss) * len(labels)
                    for index, label, score in zip(indices.tolist(), truth, scores):
                        prediction_rows.append({"window_id": val_rows[index]["window_id"], "label": int(label), "probability": score})
            val_loss = val_loss_sum / len(val_rows)
            metrics = {"epoch": epoch, "optimizer_steps": progress["optimizer_steps"],
                       "train_loss": progress["train_loss_sum"] / max(1, progress["train_examples"]),
                       "val_loss": val_loss, **metric_summary(labels_all, probabilities)}
            progress["history"].append(metrics)
            improved = progress["best_val_loss"] is None or val_loss < progress["best_val_loss"]
            if improved:
                progress["best_val_loss"] = val_loss
            progress.update(epoch=epoch + 1, next_batch=0, train_loss_sum=0.0, train_examples=0)
            write_json_atomic(args.output / "metrics.json", progress["history"])
            write_json_atomic(args.output / "validation_predictions.json", {"epoch": epoch, "predictions": prediction_rows})
            if improved:
                save_checkpoint(args.output / "best.pt", model, optimizer, scaler, progress, contract)
            save_last("running")
            print(json.dumps(metrics), flush=True)
        save_last("completed")
        return 0
    except Exception:
        save_last("failed_checkpoint_saved")
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16, help="Windows per batch; each window supplies frames-per-window images")
    parser.add_argument("--frames-per-window", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16")
    parser.add_argument("--weights", "--initial-weights", dest="weights", default="imagenet", help="imagenet (cached), none, or local EfficientNet-B0 state_dict")
    parser.add_argument("--allow-weight-download", action="store_true")
    parser.add_argument("--resume", default="auto", help="auto, none, or explicit checkpoint path")
    parser.add_argument("--allow-legacy-pts-policy", action="store_true",
                        help="Explicitly migrate a strict-PTS checkpoint; all other training contract fields must match")
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--session-seconds", type=float, default=8 * 3600)
    parser.add_argument("--stop-margin-seconds", type=float, default=180)
    parser.add_argument("--checkpoint-every-steps", type=int, default=50)
    parser.add_argument("--log-every-steps", type=int, default=10)
    parser.add_argument("--max-steps", type=int, help="Optional cumulative optimizer-step cap, useful for smoke checks")
    parser.add_argument("--dry-run", action="store_true", help="Validate manifest and files without building a model/downloading weights")
    args = parser.parse_args(argv)
    if not (0 < args.session_seconds <= 8 * 3600 and 0 <= args.stop_margin_seconds < args.session_seconds):
        parser.error("Session must be <=28800 seconds and the stop margin smaller than the session")
    if min(args.epochs, args.batch_size, args.frames_per_window, args.image_size, args.threads, args.checkpoint_every_steps, args.log_every_steps) < 1 or args.workers < 0:
        parser.error("Counts must be positive; workers may be zero")
    if args.max_steps is not None and args.max_steps < 0:
        parser.error("max-steps must be nonnegative")
    try:
        return run(args)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"Training refused: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
