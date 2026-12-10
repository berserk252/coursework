"""Verify a usable allocated H100, then train in the same Slurm task/process."""
import os
import runpy
import sys


def main():
    import torch

    if len(sys.argv) < 2:
        raise SystemExit("Usage: run_on_h100.py TRAIN_SCRIPT [training arguments]")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one CUDA GPU must be visible in this allocation")
    name = torch.cuda.get_device_name(0)
    print({"allocated_gpu": name, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "CUDA_DEVICE_ORDER": os.environ.get("CUDA_DEVICE_ORDER"),
           "SLURM_JOB_GPUS": os.environ.get("SLURM_JOB_GPUS")}, flush=True)
    if "H100" not in name.upper():
        raise RuntimeError("This training run requires one H100")
    probe = torch.ones(1, device="cuda:0")
    torch.cuda.synchronize()
    del probe
    print("H100 CUDA allocation verified; starting training in the same process", flush=True)
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
