#!/usr/bin/env bash
# 适用 Linux x86_64、RTX 3090 Ti；环境安装不启动正式训练。
set -Eeuo pipefail
# 项目根目录：从 sh/ 上移一级，所有路径均与实际 checkout 对齐。
# 参数详解（PROJECT_DIR）：项目根目录的绝对路径，是整个工程定位公共资源、配置及输出的基准。使用 BASH_SOURCE 读取脚本文件本身的位置，而非调用者执行命令时的工作目录。根目录启动器直接取脚本父目录，sh 子目录入口需要再上移一级。cd 与 pwd 的组合把相对路径转换成绝对路径。双引号保护目录中的空格及特殊字符；-- 防止目录名称被解释为命令参数。不要在这里硬编码某个服务器用户名。项目迁移到其他服务器时，只要上四级的资源目录仍然符合约定，就无需修改项目源代码。它本身并不代表数据文件夹，不能把项目根目录和共享资源根目录混为一谈。
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_PATH="$PROJECT_DIR/sh/install_swin_unet.sh"
# ENV_NAME：独立 Conda 环境名称，默认 swin_unet。已有同名环境则拒绝覆盖。
# 参数详解（ENV_NAME）：Conda 中单独用于 Swin-Unet 的虚拟环境名称，默认 swin_unet。该名称用于创建和激活环境，安装脚本先查询所有现有环境，发现同名环境就停止而不是删除覆盖，避免破坏正在运行的任务。环境内安装固定版本的 PyTorch、torchvision 及相关依赖，base 仅用于调用 Conda 管理命令。不同模型可以分别维护各自的环境，不要求与 EMCAD 完全一致。若此前安装失败留下部分环境，应先检查日志与已有环境状态，不要直接删除不明来源的环境。安装完成后再执行 conda activate swin_unet。
ENV_NAME="${ENV_NAME:-swin_unet}"
# CONDA_BASE：已有 Conda base 目录，默认自动识别；不在 base 安装项目依赖。
# 参数详解（CONDA_BASE）：已经存在的 Conda 安装根目录，不是具体环境的目录。默认通过 CONDA_EXE 或 conda info --base 获取；如果服务器的非交互 Shell 无法找到 conda，可以显式给出例如 /root/anaconda3 的真实位置。脚本通过 source 该目录下的 etc/profile.d/conda.sh 注册 Conda 的 Shell 函数，之后才能正确执行 conda activate。不会重新安装 Miniconda，也不会在 base 中安装项目包。后台子进程会继承显式设置，避免因为 SSH 关闭而丢失配置。必须确认路径属于当前用户有权限访问的安装。
CONDA_BASE="${CONDA_BASE:-}"
# PYTHON_VERSION：原README为3.7；本分支为新版依赖和 legacy 类型标注选择3.9。
# 参数详解（PYTHON_VERSION）：独立环境的 Python 版本。原作者 README 只要求3.7，未指定精确 torch 版本；当前工程包含更新的类型标注和绘图、医学指标依赖，因此选择3.9作为兼容候选，而不是声称作者原始环境就是3.9。它与选定的 torch1.13.1、torchvision0.14.1 支持范围匹配。版本变化可能导致依赖解析、旧API和数值行为差异，正式论文应记录真实运行环境。安装完成后会执行实际导入及GPU前后向测试，保存依赖清单。若某个包不兼容，应修改明确的版本约束并重新验证，不能随意升级整个环境。
PYTHON_VERSION=3.9
# TORCH_INDEX：官方 CUDA 11.7 wheel 下载源，3090 Ti 为 sm_86；需服务器驱动兼容。
# 参数详解（TORCH_INDEX）：用于获取带 CUDA 11.7 运行时的 PyTorch 官方 wheel 下载源。普通 PyPI 与 CUDA 专用索引的构建可能不同，因此安装脚本显式使用 torch 和 torchvision 的匹配 CUDA 构建。RTX3090Ti 属于 Ampere、计算能力8.6，能够使用适当版本的 CUDA；仍需服务器 NVIDIA 驱动支持所选运行时。该参数不是 CUDA Toolkit 的安装目录，也不会修改系统驱动。网络无法访问时可以设置可信镜像，但须确认下载的确为指定构建。安装后将检查 torch.version.cuda、版本字符串以及实际 GPU 前向反向传播。
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu117}"
# PIP_INDEX_URL：普通依赖下载源，可按服务器网络显式指定。
# 参数详解（PIP_INDEX_URL）：普通 Python 项目依赖的下载索引，可用可信国内镜像替代默认 PyPI 以适应服务器网络。它主要影响 NumPy、SciPy、MedPy、YACS 和可视化工具等依赖的下载来源，不应覆盖专用 torch CUDA 索引的版本选择。安装脚本只在子进程环境中设置，不改用户全局 pip 配置。依赖文件固定直接依赖版本并通过 pip check 验证声明的依赖关系，但这不等同于所有运行时功能可用。安装失败时查看当前步骤和错误日志，避免从不同环境随意复制包。
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
# INSTALL_LOG_ROOT：安装日志和进程状态，独立于正式模型权重。
# 参数详解（INSTALL_LOG_ROOT）：安装脚本的日志根目录，默认项目 sh/logs 下。每次安装创建独立的时间戳加随机后缀目录，保存 install.log、实际后台任务PID、监控进程PID、结束退出码及安装成功后导出的依赖清单。它不保存训练权重、数据或测试结果。安装与训练一样默认 nohup 后台执行，关闭 SSH 后可重新连接查看日志，但服务器重启、平台回收或磁盘不足仍可能中断任务。退出码0才表示脚本所有检查完成；仅看到启动信息不能认为环境安装成功。
INSTALL_LOG_ROOT="${INSTALL_LOG_ROOT:-$PROJECT_DIR/sh/logs}"
export ENV_NAME CONDA_BASE TORCH_INDEX PIP_INDEX_URL
if [[ "${1:-}" != "--foreground" ]]; then
    mkdir -p -- "$INSTALL_LOG_ROOT"
    # 参数详解（RUN_DIR）：一次训练实验的唯一运行目录。训练启动器在 Python 正式启动前预留这个目录，按照实际生效超参数建立层级；测试启动器要求用户指定已经训练完成的准确目录，并从其中读取 config.json 和最终轮次权重。不要仅提供 model_pth 根目录或自动寻找最新文件，因为那可能对应不同 seed、训练配置或冒烟实验。训练和测试的 PID、退出状态都与具体运行目录关联。每次测试还会在其下创建独立结果目录以防覆盖。启动器打印 RUN_OUTPUT 后，可用该绝对路径追溯权重、日志和样本清单。
    RUN_DIR="$(mktemp -d "$INSTALL_LOG_ROOT/install_swin_unet_$(date +%Y%m%d%H%M%S)_XXXXXX")"
    source "$PROJECT_DIR/background_job.bash"
    launch_background "$RUN_DIR/install.log" "$RUN_DIR" bash "$SCRIPT_PATH" --foreground "$RUN_DIR"
    exit
fi
# 参数详解（RUN_DIR）：一次训练实验的唯一运行目录。训练启动器在 Python 正式启动前预留这个目录，按照实际生效超参数建立层级；测试启动器要求用户指定已经训练完成的准确目录，并从其中读取 config.json 和最终轮次权重。不要仅提供 model_pth 根目录或自动寻找最新文件，因为那可能对应不同 seed、训练配置或冒烟实验。训练和测试的 PID、退出状态都与具体运行目录关联。每次测试还会在其下创建独立结果目录以防覆盖。启动器打印 RUN_OUTPUT 后，可用该绝对路径追溯权重、日志和样本清单。
RUN_DIR="${2:?Missing installer log directory}"
STEP=preflight
trap 'rc=$?; echo "[ERROR] step=$STEP line=$LINENO exit=$rc" >&2' ERR
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]]
if [[ -z "$CONDA_BASE" ]]; then
    if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
        # 参数详解（CONDA_BASE）：已经存在的 Conda 安装根目录，不是具体环境的目录。默认通过 CONDA_EXE 或 conda info --base 获取；如果服务器的非交互 Shell 无法找到 conda，可以显式给出例如 /root/anaconda3 的真实位置。脚本通过 source 该目录下的 etc/profile.d/conda.sh 注册 Conda 的 Shell 函数，之后才能正确执行 conda activate。不会重新安装 Miniconda，也不会在 base 中安装项目包。后台子进程会继承显式设置，避免因为 SSH 关闭而丢失配置。必须确认路径属于当前用户有权限访问的安装。
        CONDA_BASE="$("$CONDA_EXE" info --base)"
    else
        # 参数详解（CONDA_BASE）：已经存在的 Conda 安装根目录，不是具体环境的目录。默认通过 CONDA_EXE 或 conda info --base 获取；如果服务器的非交互 Shell 无法找到 conda，可以显式给出例如 /root/anaconda3 的真实位置。脚本通过 source 该目录下的 etc/profile.d/conda.sh 注册 Conda 的 Shell 函数，之后才能正确执行 conda activate。不会重新安装 Miniconda，也不会在 base 中安装项目包。后台子进程会继承显式设置，避免因为 SSH 关闭而丢失配置。必须确认路径属于当前用户有权限访问的安装。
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
