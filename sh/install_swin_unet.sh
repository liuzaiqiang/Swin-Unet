#!/usr/bin/env bash
# Linux x86_64 / NVIDIA RTX 3090 Ti。使用已有 Conda，不修改 base，不启动正式训练。
# 原作者 README: Python 3.7；当前工程兼容候选 Python 3.9 / torch 1.13.1+cu117。
set -Eeuo pipefail

# ==================== 自定义配置（留空自动识别） ====================
# 可直接编辑下面两个默认值，也可在调用时传入环境变量（优先）。
# 示例 CONDA_BASE="${CONDA_BASE:-/home/mlf/anaconda3}"
# 示例 CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/data/conda_envs/swin_unet}"
CONDA_BASE="${CONDA_BASE:-}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
ENV_NAME="${ENV_NAME:-swin_unet}"
# Python 3.9 与下面固定依赖配套；不随意改为 EMCAD 的环境版本。
PYTHON_VERSION=3.9
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu117}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
# 可选 Conda 单独镜像；为空沿用服务器已有 Conda channels。
CONDA_MIRROR="${CONDA_MIRROR:-}"
# 验证时使用哪张 GPU；例如 CUDA_VISIBLE_DEVICES=1。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# ==================================================================

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_PATH="$PROJECT_DIR/sh/install_swin_unet.sh"
INSTALL_LOG_ROOT="${INSTALL_LOG_ROOT:-$PROJECT_DIR/sh/logs}"
source "$PROJECT_DIR/conda_env.bash"
source "$PROJECT_DIR/background_job.bash"
export ENV_NAME CONDA_BASE CONDA_ENV_PREFIX TORCH_INDEX PIP_INDEX_URL CONDA_MIRROR INSTALL_LOG_ROOT

# 仅打印解析结果，不创建环境、不安装包、无需 GPU，供不同服务器预检。
if [[ "${1:-}" == --resolve-only ]]; then
    resolve_project_conda_paths
    printf 'CONDA_BASE=%s\nCONDA_ENV_PREFIX=%s\nENV_NAME=%s\n' "$CONDA_BASE" "$CONDA_ENV_PREFIX" "$ENV_NAME"
    exit 0
fi

if [[ "${1:-}" != --foreground ]]; then
    mkdir -p -- "$INSTALL_LOG_ROOT"
    RUN_DIR="$(mktemp -d "$INSTALL_LOG_ROOT/install_swin_unet_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
    JOB_WAIT_FOR_EXIT=0 JOB_RECEIPT_DIR= launch_background "$RUN_DIR/install.log" "$RUN_DIR" bash "$SCRIPT_PATH" --foreground "$RUN_DIR"
    exit
fi

RUN_DIR="${2:?Missing installer log directory}"
STEP=preflight
trap 'rc=$?; echo "[STEP FAILED] step=$STEP line=$LINENO exit=$rc; inspect $RUN_DIR/install.log" >&2' ERR
step() {
    STEP="$1"
    printf '\n[STEP START] %s %s\n' "$STEP" "$(date '+%F %T %z')"
}
# 每个外部安装命令另存阶段日志；pipefail 保留真实失败退出码。
run_logged() {
    "$@" 2>&1 | tee -a "$RUN_DIR/${STEP}.log"
}
step 01_preflight
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo '[ERROR] Linux x86_64 required' >&2; exit 1; }
resolve_project_conda_paths
printf '[INFO] CONDA_BASE=%s\n[INFO] CONDA_ENV_PREFIX=%s\n[INFO] ENV_NAME=%s\n[INFO] PYTHON_VERSION=%s\n[INFO] TORCH_INDEX=%s\n[INFO] PIP_INDEX_URL=%s\n[INFO] CONDA_MIRROR=%s\n' "$CONDA_BASE" "$CONDA_ENV_PREFIX" "$ENV_NAME" "$PYTHON_VERSION" "$TORCH_INDEX" "$PIP_INDEX_URL" "$CONDA_MIRROR"
# 不覆盖已有、残留或正在使用的任何目标目录，不删除任何环境。
[[ ! -e "$CONDA_ENV_PREFIX" && ! -L "$CONDA_ENV_PREFIX" ]] || { echo "[ERROR] Target already exists: $CONDA_ENV_PREFIX" >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo '[ERROR] nvidia-smi unavailable; check driver' >&2; exit 1; }
run_logged nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
# CUDA 11.7 的 Linux toolkit 对应驱动 >=515.43.04；最终以前后向实际检查为准。
# 不安装系统 CUDA Toolkit，不修改驱动。
set +u
source "$CONDA_BASE/etc/profile.d/conda.sh"
set -u

step 02_create_conda_env
channels=()
if [[ -n "$CONDA_MIRROR" ]]; then channels=(--override-channels -c "$CONDA_MIRROR"); fi
run_logged "$CONDA_BASE/bin/conda" create -y --prefix "$CONDA_ENV_PREFIX" "${channels[@]}" "python=$PYTHON_VERSION" pip
activate_project_env
[[ "$(realpath -- "$CONDA_PREFIX")" == "$CONDA_ENV_PREFIX" ]] || { echo '[ERROR] Activated wrong environment' >&2; exit 1; }
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg
# 不改全局 pip 配置；避免环境中的额外源或约束替换固定 CUDA wheel。
export PIP_CONFIG_FILE=/dev/null PIP_DEFAULT_TIMEOUT=120 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_NO_INDEX PIP_CONSTRAINT PIP_REQUIREMENT PIP_TARGET PIP_PREFIX PIP_USER

step 03_bootstrap_python_tools
run_logged python -m pip install --retries 5 --upgrade "pip==24.3.1" "setuptools==69.5.1" "wheel==0.43.0"
step 04_pytorch_cuda
# 仅从 CUDA 专用源下载 torch/torchvision；其余依赖使用普通 PyPI。
WHEEL_DIR="$RUN_DIR/torch_wheels"
mkdir -p -- "$WHEEL_DIR"
run_logged python -m pip download --retries 5 --only-binary=:all: --no-deps --index-url "$TORCH_INDEX" --dest "$WHEEL_DIR" torch==1.13.1+cu117 torchvision==0.14.1+cu117
run_logged python -m pip install --retries 5 -c "$PROJECT_DIR/sh/requirements_swin_unet.txt" "$WHEEL_DIR"/*.whl
step 05_project_dependencies
run_logged python -m pip install --retries 5 -c "$PROJECT_DIR/sh/requirements_swin_unet.txt" -r "$PROJECT_DIR/sh/requirements_swin_unet.txt"
run_logged python -m pip check

step 06_runtime_validation
cd "$PROJECT_DIR"
run_logged python - <<'PY'
import importlib
import sys
import platform
import numpy as np
import torch
import torchvision
from types import SimpleNamespace
from config import get_config
from networks.vision_transformer import SwinUnet
for module in ("numpy", "scipy", "h5py", "medpy", "SimpleITK", "timm", "einops", "yacs", "yaml", "tensorboardX", "segmentation_mask_overlay"):
    importlib.import_module(module)
    print("IMPORT PASS:", module)
assert sys.version_info[:2] == (3, 9), sys.version
print("Python:", platform.python_version(), "cuDNN:", torch.backends.cudnn.version())
torch.from_numpy(np.zeros((2, 2), dtype=np.float32)).numpy()
assert torch.__version__ == "1.13.1+cu117", torch.__version__
assert torchvision.__version__ == "0.14.1+cu117", torchvision.__version__
assert torch.cuda.is_available(), "CUDA unavailable"
assert torch.version.cuda == "11.7"
device = torch.device("cuda:0")
print("GPU:", torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device))
args = SimpleNamespace(cfg="configs/swin_tiny_patch4_window7_224_lite.yaml", opts=None, img_size=224,
    batch_size=1, zip=False, cache_mode="part", resume=None, accumulation_steps=None,
    use_checkpoint=False, amp_opt_level=None, tag=None, eval=False, throughput=False)
net = SwinUnet(get_config(args), img_size=224, num_classes=9).to(device)
net.train()
x = torch.randn(1, 1, 224, 224, device=device)
out = net(x)
assert out.shape == (1, 9, 224, 224) and torch.isfinite(out).all()
out.square().mean().backward()
grads = [p.grad for p in net.parameters() if p.grad is not None]
assert grads and all(torch.isfinite(g).all().item() for g in grads) and any(g.abs().max().item() > 0 for g in grads)
torch.cuda.synchronize()
# Verify strict reload and evaluation path on synthetic data.
import io
from utils import calculate_metric_percase
buf = io.BytesIO()
torch.save(net.state_dict(), buf)
buf.seek(0)
net.load_state_dict(torch.load(buf, map_location="cpu"), strict=True)
del buf, out, grads
net.eval()
with torch.no_grad():
    pred = net(x)
assert pred.shape == (1, 9, 224, 224) and torch.isfinite(pred).all()
empty = np.zeros((2, 2, 2), dtype=np.uint8)
nonempty = empty.copy()
nonempty[0, 0, 0] = 1
assert calculate_metric_percase(nonempty.copy(), empty.copy()) == (1.0, 0.0)
assert calculate_metric_percase(empty.copy(), nonempty.copy()) == (0.0, 0.0)
assert calculate_metric_percase(empty.copy(), empty.copy()) == (0.0, 0.0)
assert calculate_metric_percase(nonempty.copy(), nonempty.copy()) == (1.0, 0.0)
print("Synthetic forward/backward, strict reload, inference and author empty-mask rules PASS; pretrained and real data NOT tested")
PY

step 07_manifests
python -m pip freeze > "$RUN_DIR/pip-freeze.txt"
conda list --explicit > "$RUN_DIR/conda-explicit.txt"
printf 'CONDA_BASE=%s\nCONDA_ENV_PREFIX=%s\n' "$CONDA_BASE" "$CONDA_ENV_PREFIX" > "$RUN_DIR/conda-paths.txt"
echo "[INSTALL SUCCESS] $CONDA_PREFIX"
printf 'Use: conda activate %q\n' "$CONDA_ENV_PREFIX"
printf 'CONDA_BASE=%s\nCONDA_ENV_PREFIX=%s\n' "$CONDA_BASE" "$CONDA_ENV_PREFIX"
echo '真实数据、预训练权重及完整训练未在安装阶段验证。'
