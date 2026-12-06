#!/usr/bin/env bash
# Linux x86_64 / NVIDIA RTX 3090 Ti。使用已有 Conda，不修改 base，不启动正式训练。
# 原作者 README: Python 3.7；当前工程兼容候选 Python 3.9 / torch 1.13.1+cu117。
# 严格安装模式，-E 让 ERR trap 能传播至函数等上下文，便于定位安装失败步骤。
set -Eeuo pipefail

# ==================== 自定义配置（留空自动识别） ====================
# 可直接编辑下面两个默认值，也可在调用时传入环境变量（优先）。
# 示例 CONDA_BASE="${CONDA_BASE:-/home/mlf/anaconda3}"
# 示例 CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/data/conda_envs/swin_unet}"
# Conda 主程序位置，可按服务器设置；空值允许自动解析。
CONDA_BASE="${CONDA_BASE:-}"
# 目标模型环境路径，避免污染已有 base。
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
# 默认环境名 swin_unet。
ENV_NAME="${ENV_NAME:-swin_unet}"
# Python 3.9 与下面固定依赖配套；不随意改为 EMCAD 的环境版本。
# 选择 Python3.9 作为当前兼容环境版本，不是原论文必须使用的唯一版本。
PYTHON_VERSION=3.9
# PyTorch CUDA11.7 wheel 索引，安装脚本固定 torch1.13.1+cu117 与 torchvision0.14.1+cu117。驱动仍须支持对应CUDA运行时。
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu117}"
# Python 普通依赖索引，可显式覆盖为可访问镜像。
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
# 可选 Conda 单独镜像；为空沿用服务器已有 Conda channels。
# 可选 Conda 镜像地址，非空时替换默认 channels。
CONDA_MIRROR="${CONDA_MIRROR:-}"
# 验证时使用哪张 GPU；例如 CUDA_VISIBLE_DEVICES=1。
# 限定安装验收时使用的GPU；不会替所有用户改变系统GPU设置。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# ==================================================================

# 按脚本路径找到项目根，以便读取环境辅助脚本和依赖约束。
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_PATH="$PROJECT_DIR/sh/install_swin_unet.sh"
# 安装日志目录，便于排查下载、构建、导入与CUDA验证。
INSTALL_LOG_ROOT="${INSTALL_LOG_ROOT:-$PROJECT_DIR/sh/logs}"
# 加载通用 Conda 定位/激活函数。
source "$PROJECT_DIR/conda_env.bash"
# 加载共用后台监督函数，安装日志及退出状态与训练管理方式一致。
source "$PROJECT_DIR/background_job.bash"
# 将安装配置 export 给重新启动的后台 installer。
export ENV_NAME CONDA_BASE CONDA_ENV_PREFIX TORCH_INDEX PIP_INDEX_URL CONDA_MIRROR INSTALL_LOG_ROOT

# 仅打印解析结果，不创建环境、不安装包、无需 GPU，供不同服务器预检。
# --resolve-only 只打印解析后的 Conda 路径，不创建或更改环境。
if [[ "${1:-}" == --resolve-only ]]; then
    resolve_project_conda_paths
    printf 'CONDA_BASE=%s\nCONDA_ENV_PREFIX=%s\nENV_NAME=%s\n' "$CONDA_BASE" "$CONDA_ENV_PREFIX" "$ENV_NAME"
    exit 0
fi

# 默认后台安装；--foreground 是内部 worker 模式。
if [[ "${1:-}" != --foreground ]]; then
    mkdir -p -- "$INSTALL_LOG_ROOT"
    # 使用唯一目录记录每次安装，避免覆盖以前日志。
    RUN_DIR="$(mktemp -d "$INSTALL_LOG_ROOT/install_swin_unet_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
    # 通过共用启动器后台运行实际安装任务，终端返回不代表安装完成。
    JOB_WAIT_FOR_EXIT=0 JOB_RECEIPT_DIR= launch_background "$RUN_DIR/install.log" "$RUN_DIR" bash "$SCRIPT_PATH" --foreground "$RUN_DIR"
    exit
fi

# 前台安装器要求外层传入现有日志目录。
RUN_DIR="${2:?Missing installer log directory}"
STEP=preflight
# 捕获安装错误并记录当前步骤、行号、退出码，便于定位真正失败位置。
trap 'rc=$?; echo "[STEP FAILED] step=$STEP line=$LINENO exit=$rc; inspect $RUN_DIR/install.log" >&2' ERR
# step 函数更新当前安装阶段名称并打印时间。
step() {
    STEP="$1"
    printf '\n[STEP START] %s %s\n' "$STEP" "$(date '+%F %T %z')"
}
# 每个外部安装命令另存阶段日志；pipefail 保留真实失败退出码。
# run_logged 将命令输出同时写入当前步骤日志；pipefail 保留管道上游失败。
run_logged() {
    "$@" 2>&1 | tee -a "$RUN_DIR/${STEP}.log"
}
# 进入安装前检查阶段。
step 01_preflight
# 本脚本面向 Linux x86_64 的CUDA环境，不适用于Windows PowerShell直接执行。
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo '[ERROR] Linux x86_64 required' >&2; exit 1; }
# 解析 Conda 主目录与目标环境实际路径。
resolve_project_conda_paths
printf '[INFO] CONDA_BASE=%s\n[INFO] CONDA_ENV_PREFIX=%s\n[INFO] ENV_NAME=%s\n[INFO] PYTHON_VERSION=%s\n[INFO] TORCH_INDEX=%s\n[INFO] PIP_INDEX_URL=%s\n[INFO] CONDA_MIRROR=%s\n' "$CONDA_BASE" "$CONDA_ENV_PREFIX" "$ENV_NAME" "$PYTHON_VERSION" "$TORCH_INDEX" "$PIP_INDEX_URL" "$CONDA_MIRROR"
# 不覆盖已有、残留或正在使用的任何目标目录，不删除任何环境。
# 如果目标环境已经存在则拒绝覆盖，保护已有安装内容。
[[ ! -e "$CONDA_ENV_PREFIX" && ! -L "$CONDA_ENV_PREFIX" ]] || { echo "[ERROR] Target already exists: $CONDA_ENV_PREFIX" >&2; exit 1; }
# 检查 nvidia-smi 是否可用，确认基本驱动工具存在。
command -v nvidia-smi >/dev/null || { echo '[ERROR] nvidia-smi unavailable; check driver' >&2; exit 1; }
# 记录GPU型号与驱动版本用于后续CUDA问题排查。
run_logged nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
# CUDA 11.7 的 Linux toolkit 对应驱动 >=515.43.04；最终以前后向实际检查为准。
# 不安装系统 CUDA Toolkit，不修改驱动。
# Conda 初始化脚本可能引用未定义变量，因此临时关闭 nounset。
set +u
# 载入 conda.sh 以获得 conda activate Shell 函数。
source "$CONDA_BASE/etc/profile.d/conda.sh"
# 初始化后恢复严格未定义变量检查。
set -u

# 正式创建独立环境的阶段。
step 02_create_conda_env
# 创建 channels 参数数组；空数组时不添加额外参数。
channels=()
# 指定镜像时覆盖 channels，避免多个源混合。
if [[ -n "$CONDA_MIRROR" ]]; then channels=(--override-channels -c "$CONDA_MIRROR"); fi
# 使用已解析的 Conda 主程序创建指定 prefix 的 Python3.9 环境。
run_logged "$CONDA_BASE/bin/conda" create -y --prefix "$CONDA_ENV_PREFIX" "${channels[@]}" "python=$PYTHON_VERSION" pip
# 激活目标环境。
activate_project_env
# 校验 CONDA_PREFIX 与预期完全一致，防止误安装到 base。
[[ "$(realpath -- "$CONDA_PREFIX")" == "$CONDA_ENV_PREFIX" ]] || { echo '[ERROR] Activated wrong environment' >&2; exit 1; }
# 清理可能导致混用其他Python环境的路径变量。
unset PYTHONPATH PYTHONHOME
# PYTHONNOUSERSITE 禁用用户级 site-packages；MPLBACKEND=Agg 支持无图形服务器绘图。
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg
# 不改全局 pip 配置；避免环境中的额外源或约束替换固定 CUDA wheel。
# 减少宿主 pip 配置对固定安装行为的干扰，并设置下载超时。
export PIP_CONFIG_FILE=/dev/null PIP_DEFAULT_TIMEOUT=120 PIP_DISABLE_PIP_VERSION_CHECK=1
# 清除外部 pip 约束、目标目录、附加源等潜在干扰变量。
unset PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_NO_INDEX PIP_CONSTRAINT PIP_REQUIREMENT PIP_TARGET PIP_PREFIX PIP_USER

# 先安装固定版本 pip、setuptools 与 wheel 工具。
step 03_bootstrap_python_tools
run_logged python -m pip install --retries 5 --upgrade "pip==24.3.1" "setuptools==69.5.1" "wheel==0.43.0"
# 进入 PyTorch/CUDA 依赖安装阶段。
step 04_pytorch_cuda
# 仅从 CUDA 专用源下载 torch/torchvision；其余依赖使用普通 PyPI。
# 为下载的CUDA wheel 单独建立目录。
WHEEL_DIR="$RUN_DIR/torch_wheels"
mkdir -p -- "$WHEEL_DIR"
# 从 PyTorch CUDA11.7 索引下载指定二进制 wheel，不自动解析依赖。这样可以明确区分 CPU wheel 与 CUDA wheel。
run_logged python -m pip download --retries 5 --only-binary=:all: --no-deps --index-url "$TORCH_INDEX" --dest "$WHEEL_DIR" torch==1.13.1+cu117 torchvision==0.14.1+cu117
# 安装下载好的 torch/torchvision wheel，同时使用项目依赖约束。
run_logged python -m pip install --retries 5 -c "$PROJECT_DIR/sh/requirements_swin_unet.txt" "$WHEEL_DIR"/*.whl
# 随后安装其他项目依赖。
step 05_project_dependencies
# 通过 requirements 文件限制兼容版本，例如 NumPy、MedPy、Matplotlib、timm 等；不能只看 pip install 是否结束。
run_logged python -m pip install --retries 5 -c "$PROJECT_DIR/sh/requirements_swin_unet.txt" -r "$PROJECT_DIR/sh/requirements_swin_unet.txt"
# pip check 检查已安装依赖之间的版本约束是否冲突。
run_logged python -m pip check

# 进入真实运行验收，除了导入还执行合成前向、反向、严格保存/重载和空掩膜指标检查。
step 06_runtime_validation
cd "$PROJECT_DIR"
# 下面是通过 heredoc 传给 Python 的验收代码。它构造224×224单通道输入的真实 SwinUnet，检查9通道输出、有限梯度、state_dict 严格重载及 MedPy 空掩膜规则。它不加载真实预训练或
# 完整 Synapse，因此不能代表正式训练已通过。注意 PY 结束标记必须独占一行，不能被 Shell 注释破坏。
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

# 安装验收后记录实际依赖清单，用于不同服务器环境对比与复现。
step 07_manifests
# 保存 pip 安装包及版本。
python -m pip freeze > "$RUN_DIR/pip-freeze.txt"
# 保存 Conda 显式包清单。
conda list --explicit > "$RUN_DIR/conda-explicit.txt"
# 保存实际 Conda 路径，后续可直接用于训练启动命令。
printf 'CONDA_BASE=%s\nCONDA_ENV_PREFIX=%s\n' "$CONDA_BASE" "$CONDA_ENV_PREFIX" > "$RUN_DIR/conda-paths.txt"
# 只有前面各阶段均成功才打印安装成功标志。
echo "[INSTALL SUCCESS] $CONDA_PREFIX"
# 给出后续激活该环境的命令。
printf 'Use: conda activate %q\n' "$CONDA_ENV_PREFIX"
printf 'CONDA_BASE=%s\nCONDA_ENV_PREFIX=%s\n' "$CONDA_BASE" "$CONDA_ENV_PREFIX"
echo '真实数据、预训练权重及完整训练未在安装阶段验证。'
