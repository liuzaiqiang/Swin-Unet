#!/usr/bin/env bash
# 适用 Linux x86_64、RTX 3090 Ti；环境安装不启动正式训练。
set -Eeuo pipefail
# 项目根目录：从 sh/ 上移一级，所有路径均与实际 checkout 对齐。
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_PATH="$PROJECT_DIR/sh/install_swin_unet.sh"
# ENV_NAME：独立 Conda 环境名称，默认 swin_unet。已有同名环境则拒绝覆盖。
ENV_NAME="${ENV_NAME:-swin_unet}"
# CONDA_BASE：已有 Conda base 目录，默认自动识别；不在 base 安装项目依赖。
CONDA_BASE="${CONDA_BASE:-}"
# PYTHON_VERSION：原README为3.7；本分支为新版依赖和 legacy 类型标注选择3.9。
PYTHON_VERSION=3.9
# TORCH_INDEX：官方 CUDA 11.7 wheel 下载源，3090 Ti 为 sm_86；需服务器驱动兼容。
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu117}"
# PIP_INDEX_URL：普通依赖下载源，可按服务器网络显式指定。
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
# INSTALL_LOG_ROOT：安装日志和进程状态，独立于正式模型权重。
INSTALL_LOG_ROOT="${INSTALL_LOG_ROOT:-$PROJECT_DIR/sh/logs}"
export ENV_NAME CONDA_BASE TORCH_INDEX PIP_INDEX_URL
if [[ "${1:-}" != "--foreground" ]]; then
    mkdir -p -- "$INSTALL_LOG_ROOT"
    RUN_DIR="$(mktemp -d "$INSTALL_LOG_ROOT/install_swin_unet_$(date +%Y%m%d%H%M%S)_XXXXXX")"
    source "$PROJECT_DIR/background_job.bash"
    launch_background "$RUN_DIR/install.log" "$RUN_DIR" bash "$SCRIPT_PATH" --foreground "$RUN_DIR"
    exit
fi
RUN_DIR="${2:?Missing installer log directory}"
STEP=preflight
trap 'rc=$?; echo "[ERROR] step=$STEP line=$LINENO exit=$rc" >&2' ERR
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]]
if [[ -z "$CONDA_BASE" ]]; then
    if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
        CONDA_BASE="$("$CONDA_EXE" info --base)"
    else
        CONDA_BASE="$(conda info --base)"
    fi
fi
source "$CONDA_BASE/etc/profile.d/conda.sh"
# 只检查环境列表，不删除、不覆盖已有环境，避免影响现存实验。
ENV_JSON="$(conda env list --json)"
if "$CONDA_BASE/bin/python" -c 'import json,sys,pathlib; sys.exit(0 if any(pathlib.Path(p).name==sys.argv[2] for p in json.loads(sys.argv[1])["envs"]) else 1)' "$ENV_JSON" "$ENV_NAME"; then
    echo "[ERROR] Environment already exists: $ENV_NAME" >&2
    exit 1
fi
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
STEP=create_env
echo "[STEP] $STEP"
conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION" pip
conda activate "$ENV_NAME"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg
STEP=install_pytorch
echo "[STEP] $STEP"
python -m pip install --upgrade "pip<25" "setuptools<70" wheel
python -m pip install --index-url "$TORCH_INDEX" torch==1.13.1+cu117 torchvision==0.14.1+cu117
STEP=install_dependencies
echo "[STEP] $STEP"
python -m pip install -r "$PROJECT_DIR/sh/requirements_swin_unet.txt"
python -m pip check
STEP=verify_runtime
echo "[STEP] $STEP"
cd "$PROJECT_DIR"
python - <<'PY'
import importlib
import torch
import torchvision
from types import SimpleNamespace
from config import get_config
from networks.vision_transformer import SwinUnet
for module in ("numpy", "scipy", "h5py", "medpy", "SimpleITK", "timm", "einops", "yacs", "yaml", "tensorboardX", "segmentation_mask_overlay"):
    importlib.import_module(module)
    print("IMPORT PASS:", module)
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
assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
torch.cuda.synchronize()
print("Synthetic model forward/backward PASS; pretrained and real data NOT tested")
PY
STEP=manifest
python -m pip freeze > "$RUN_DIR/pip-freeze.txt"
conda list --explicit > "$RUN_DIR/conda-explicit.txt"
echo "[INSTALL SUCCESS] $CONDA_PREFIX"
echo "Use: conda activate $ENV_NAME"
