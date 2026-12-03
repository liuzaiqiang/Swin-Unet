"""与 EMCAD 相同：以仓库根目录为锚点，不依赖调用者当前工作目录。"""
from pathlib import Path
import re
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent
SHARED_ROOT = PROJECT_ROOT.joinpath("..", "..", "..", "..").resolve()
DATA_ROOT = SHARED_ROOT / "data"
PRETRAINED_ROOT = SHARED_ROOT / "pretrained_pth"
# Swin 子目录是本工程约定，并非 EMCAD 已有的 PVT 权重目录。
DEFAULT_PRETRAINED = PRETRAINED_ROOT / "swin" / "swin_tiny_patch4_window7_224.pth"
SYNAPSE_ROOT = DATA_ROOT / "Synapse"
SYNAPSE_LIST = SYNAPSE_ROOT / "lists" / "lists_Synapse"
ORGAN_NAMES = ("aorta", "gallbladder", "left kidney", "right kidney",
               "liver", "pancreas", "spleen", "stomach")

def check_splits(list_dir):
    """拒绝患者级交叉；不创建、修改或随机重新划分公共数据。"""
    sets = {}
    for name in ("train", "val", "test_vol"):
        path = Path(list_dir) / (name + ".txt")
        lines = [s.strip() for s in path.read_text().splitlines() if s.strip()]
        if not lines or len(set(lines)) != len(lines):
            raise ValueError("Empty or duplicate split: " + str(path))
        ids = set()
        for line in lines:
            m = re.fullmatch(r"(case\d+)(?:_slice\d+)?(?:\.npz)?", line)
            if m is None:
                raise ValueError("Unsupported Synapse manifest entry: " + line)
            ids.add(m.group(1))
        sets[name] = ids
    for a, b in (("train", "val"), ("train", "test_vol"), ("val", "test_vol")):
        if sets[a] & sets[b]:
            raise ValueError("Patient leakage {} / {}: {}".format(a, b, sorted(sets[a] & sets[b])))

def reserve_run_dir(args):
    """以实际生效学习率等参数构建目录，独立时间戳防止覆盖旧实验。"""
    root = Path(args.output_dir).expanduser().resolve()
    base = root / args.dataset / "encoder_swin_tiny_lite" / ("img_" + str(args.img_size)) / ("batch_" + str(args.batch_size)) / ("epochs_" + str(args.max_epochs)) / ("lr_" + str(args.base_lr)) / ("seed_" + str(args.seed))
    stamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
    run = base / stamp
    run.mkdir(parents=True, exist_ok=False)
    return str(run)

def sha256_file(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def manifest_hashes(list_dir):
    return {name: sha256_file(Path(list_dir) / (name + ".txt"))
            for name in ("train", "val", "test_vol")}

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
    parser.add_argument("--smoke_test", type=int, choices=[0, 1], required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_epochs < 1:
        parser.error("batch_size and max_epochs must be positive")
    args.dataset = "Synapse"
    args.img_size = 224
    args.base_lr = effective_base_lr(args.base_lr, args.batch_size)
    if args.smoke_test:
        args.output_dir = str(Path(args.output_dir) / "SMOKE_TEST")
        args.max_epochs = 1
    print(reserve_run_dir(args))
