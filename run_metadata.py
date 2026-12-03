"""Experiment provenance: read-only diagnostics, no model forward or RNG consumption."""
import json
import logging
import os
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

from project_paths import PROJECT_ROOT
from file_load_audit import replay_early_to_file


def git_query(*args):
    try:
        result = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                                text=True, timeout=5, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment_snapshot(torch):
    # Only allowlisted variables; never dump credentials or the entire environment.
    packages = {}
    for name in ("torch", "torchvision", "numpy", "scipy", "h5py", "MedPy",
                 "timm", "einops", "yacs", "tensorboardX", "SimpleITK",
                 "segmentation-mask-overlay", "matplotlib"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    status = git_query("status", "--porcelain", "--untracked-files=no")
    devices = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(i)
            devices.append({"logical_index": i, "name": prop.name,
                            "total_memory_bytes": prop.total_memory,
                            "compute_capability": [prop.major, prop.minor]})
    return {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "hostname": platform.node(), "platform": platform.platform(),
        "pid": os.getpid(), "cwd": os.getcwd(), "argv": sys.argv,
        "python_executable": sys.executable, "python_version": platform.python_version(),
        "environment": {k: os.environ.get(k) for k in (
            "CONDA_BASE", "CONDA_ENV_PREFIX", "CONDA_PREFIX", "CUDA_VISIBLE_DEVICES",
            "PYTHONNOUSERSITE", "RUN_ID", "RUN_PURPOSE")},
        "git": {"commit": git_query("rev-parse", "HEAD"),
                "branch": git_query("rev-parse", "--abbrev-ref", "HEAD"),
                "tracked_dirty": None if status is None else bool(status),
                "tracked_status": status, "untracked_files_not_checked": True},
        "packages": packages, "torch_version": str(torch.__version__),
        "cuda_build_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cuda_devices": devices,
    }


def persist_json(path, payload):
    # Exclusive creation prevents overwriting metadata from an earlier experiment.
    path = Path(path)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    logging.info("METADATA_SAVED %s\n%s", path, json.dumps(payload, ensure_ascii=False, indent=2))


def configure_run_logging(path):
    # One handler per destination; launcher's nohup log captures stdout/stderr too.
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s.%(msecs)03d] %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S",
                        handlers=[logging.FileHandler(path, encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)], force=True)
    replay_early_to_file()
