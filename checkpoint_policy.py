"""Resolve a formal evaluation checkpoint without selecting by test metrics."""
import json
import sys
from pathlib import Path


def resolve_checkpoint(run_dir, run_config, explicit=None):
    if run_config.get("protocol") != "author18-12_fixed_final_epoch" or run_config["args"].get("smoke_test"):
        raise ValueError("Incompatible protocol or smoke run")
    if explicit:
        return Path(explicit).expanduser().resolve()
    args = run_config["args"]
    if "save_last" not in args:
        # Compatibility with runs created before the SAVE_LAST switch existed.
        name = "epoch_{}.pth".format(args["max_epochs"] - 1)
    elif args["save_last"] == 1:
        index = Path(run_dir) / "last.json"
        name = json.loads(index.read_text(encoding="utf-8"))["checkpoint"] if index.is_file() else "last.pth"
        if Path(name).name != name:
            raise ValueError("Invalid final checkpoint filename in last.json")
    elif args["save_last"] == 0:
        raise ValueError("SAVE_LAST=0: no final checkpoint; specify CHECKPOINT explicitly or train with SAVE_LAST=1")
    else:
        raise ValueError("Invalid save_last in training config")
    return (Path(run_dir) / name).expanduser().resolve()


if __name__ == "__main__":
    root = Path(sys.argv[1])
    config = json.loads((root / "config.json").read_text())
    print(resolve_checkpoint(root, config, sys.argv[2] if len(sys.argv) > 2 else None))
