"""与 EMCAD 相同：以仓库根目录为锚点，不依赖调用者当前工作目录。"""
from pathlib import Path
import re
from datetime import datetime
from file_load_audit import file_load, load_ok

PROJECT_ROOT = Path(__file__).resolve().parent
SHARED_ROOT = PROJECT_ROOT.joinpath("..", "..", "..", "..").resolve()
DATA_ROOT = SHARED_ROOT / "data"
PRETRAINED_ROOT = SHARED_ROOT / "pretrained_pth"
DEFAULT_CFG = PROJECT_ROOT / "configs" / "swin_tiny_patch4_window7_224_lite.yaml"
# Swin 子目录是本工程约定，并非 EMCAD 已有的 PVT 权重目录。
DEFAULT_PRETRAINED = PRETRAINED_ROOT / "swin" / "swin_tiny_patch4_window7_224.pth"
SYNAPSE_ROOT = DATA_ROOT / "Synapse"
SYNAPSE_LIST = SYNAPSE_ROOT / "lists" / "lists_Synapse"
ORGAN_NAMES = ("aorta", "gallbladder", "left kidney", "right kidney",
               "liver", "pancreas", "spleen", "stomach")

# 固定官方18/12患者名单。只验证，不生成新划分，也不修改公共资源。
OFFICIAL_CASES = {
    "train": frozenset(["case0005","case0006","case0007","case0009","case0010","case0021","case0023","case0024","case0026","case0027","case0028","case0030","case0031","case0033","case0034","case0037","case0039","case0040"]),
    "test_vol": frozenset(["case0001","case0002","case0003","case0004","case0008","case0022","case0025","case0029","case0032","case0035","case0036","case0038"]),
}

def check_splits(list_dir):
    """原论文协议：18训练病例、12测试病例；不要求 val.txt。"""
    for name, expected in OFFICIAL_CASES.items():
        path = Path(list_dir) / (name + ".txt")
        with file_load("split_manifest", path, report_success=False):
            lines = [s.strip() for s in path.read_text().splitlines() if s.strip()]
            if not lines or len(set(lines)) != len(lines):
                raise ValueError("Empty or duplicate split: " + str(path))
            ids = set()
            for line in lines:
                pattern = r"(case\d+)_slice\d+(?:\.npz)?" if name == "train" else r"(case\d+)"
                m = re.fullmatch(pattern, line)
                if m is None:
                    raise ValueError("Unsupported Synapse manifest entry: " + line)
                ids.add(m.group(1))
            if ids != expected:
                raise ValueError("Official split mismatch {}: missing={}, extra={}".format(
                    name, sorted(expected - ids), sorted(ids - expected)))
            if name == "test_vol" and len(lines) != 12:
                raise ValueError("Expected exactly 12 test volumes")
        load_ok("split_manifest", path, "entries={} cases={} official_split_verified=true".format(len(lines), len(ids)))


def reserve_run_dir(args):
    """以实际生效学习率等参数构建目录，独立时间戳防止覆盖旧实验。"""
    if args.dataset != "Synapse":
        raise ValueError("This experiment path builder supports Synapse only")
    root = Path(args.output_dir).expanduser().resolve()
    base = root / args.dataset / "protocol_author18-12" / "encoder_swin_tiny_lite" / ("img_" + str(args.img_size)) / ("batch_" + str(args.batch_size)) / ("epochs_" + str(args.max_epochs)) / ("lr_" + str(args.base_lr)) / ("seed_" + str(args.seed))
    mode = "off" if not args.synapse_online_eval_enabled or args.smoke_test else ("n{}_min{}".format(args.synapse_topk_size, args.synapse_topk_dice_threshold) if args.synapse_topk_enabled else "best_only")
    base = base / ("online_" + mode)
    # 秒级真实启动时间；极少数同秒预留冲突等待下一秒，不覆盖已有实验。
    import time
    while True:
        stamp = datetime.now().strftime("%Y%m%d%H%M%S")
        run = base / stamp
        try:
            run.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            time.sleep(1)
            continue
        return str(run)

def sha256_file(path):
    import hashlib
    digest = hashlib.sha256()
    with file_load("sha256_read", path, report_success=False):
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()

def manifest_hashes(list_dir):
    return {name: sha256_file(Path(list_dir) / (name + ".txt"))
            for name in ("train", "test_vol")}

def effective_base_lr(base_lr, batch_size):
    """保持原训练入口的学习率缩放规则，供 Shell 预留目录共同调用。"""
    return base_lr * (batch_size / 24) if batch_size != 24 and batch_size % 6 == 0 else base_lr

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Reserve a unique training run before nohup")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--max_epochs", type=int, required=True)
    parser.add_argument("--base_lr", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--synapse_online_eval_enabled", type=int, choices=[0,1], default=1)
    parser.add_argument("--synapse_topk_enabled", type=int, choices=[0,1], default=1)
    parser.add_argument("--synapse_topk_size", type=int, default=6)
    parser.add_argument("--synapse_topk_dice_threshold", type=float, default=0.0)
    parser.add_argument("--smoke_test", type=int, choices=[0, 1], required=True)
    args = parser.parse_args()
    from synapse_topk import validate_topk_config
    validate_topk_config(args.synapse_topk_enabled, args.synapse_topk_size, args.synapse_topk_dice_threshold)
    if args.batch_size < 1 or args.max_epochs < 1:
        parser.error("batch_size and max_epochs must be positive")
    args.dataset = "Synapse"
    args.img_size = 224
    args.base_lr = effective_base_lr(args.base_lr, args.batch_size)
    if args.smoke_test:
        args.output_dir = str(Path(args.output_dir) / "SMOKE_TEST")
        args.max_epochs = 1
    print(reserve_run_dir(args))
