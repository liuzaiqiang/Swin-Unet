#!/usr/bin/env bash
# 统一入口：此文件只委托根目录 train.sh，后者负责解析全部超参数、预留实验目录及后台启动。
# 使用 Bash 的 BASH_SOURCE 定位脚本自身，不依赖用户当前终端的工作目录，因此从项目根目录、
# sh 子目录或任意绝对路径调用均可；路径存在空格时也应保持完整引用。
set -euo pipefail
# 服务器自定义 Conda 配置（留空自动识别，可在命令行覆盖）。
export CONDA_BASE="${CONDA_BASE:-}"
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
export ENV_NAME="${ENV_NAME:-swin_unet}"
# 参数详解（PROJECT_DIR）：项目根目录的绝对路径，是整个工程定位公共资源、配置及输出的基准。使用 BASH_SOURCE 读取脚本文件本身的位置，而非调用者执行命令时的工作目录。根目录启动器直接取脚本父目录，sh 子目录入口需要再上移一级。cd 与 pwd 的组合把相对路径转换成绝对路径。双引号保护目录中的空格及特殊字符；-- 防止目录名称被解释为命令参数。不要在这里硬编码某个服务器用户名。项目迁移到其他服务器时，只要上四级的资源目录仍然符合约定，就无需修改项目源代码。它本身并不代表数据文件夹，不能把项目根目录和共享资源根目录混为一谈。
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# 常用超参数集中在入口，允许命令行环境变量覆盖。
export BATCH_SIZE="${BATCH_SIZE:-24}"
export MAX_EPOCHS="${MAX_EPOCHS:-150}"
export BASE_LR="${BASE_LR:-0.05}"
export SEED="${SEED:-1234}"
export NUM_WORKERS="${NUM_WORKERS:-8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# 最后一轮保存开关：0 不保存；1 正常结束后仅保存一次 last.pth。
export SAVE_LAST="${SAVE_LAST:-1}"
# 在线观察开关：0完全不读取12例，1每轮Dice观察；TopN开关为0时仅记录 best.pth。
export SYNAPSE_ONLINE_EVAL_ENABLED="${SYNAPSE_ONLINE_EVAL_ENABLED:-1}"
export SYNAPSE_TOPK_ENABLED="${SYNAPSE_TOPK_ENABLED:-1}"
# N为榜单容量；默认6，百分比阈值0.0可改，例如80.0。排名依据未舍入Dice。
export SYNAPSE_TOPK_SIZE="${SYNAPSE_TOPK_SIZE:-6}"
export SYNAPSE_TOPK_DICE_THRESHOLD="${SYNAPSE_TOPK_DICE_THRESHOLD:-0.0}"
# exec 替换当前脚本进程，不额外创建一层等待训练的 Shell；真正的后台任务由根脚本统一管理。
exec bash "$PROJECT_DIR/train.sh" "$@"
