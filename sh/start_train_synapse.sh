#!/usr/bin/env bash
# 统一入口：此文件只委托根目录 train.sh，后者负责解析全部超参数、预留实验目录及后台启动。
# 使用 Bash 的 BASH_SOURCE 定位脚本自身，不依赖用户当前终端的工作目录，因此从项目根目录、
# sh 子目录或任意绝对路径调用均可；路径存在空格时也应保持完整引用。
# Bash 严格模式：-e 遇到未处理的非零退出码终止，-u 未定义变量报错，pipefail 让管道中任一失败反映到退出状态。用于避免错误配置后仍继续训练。
set -euo pipefail
# 服务器自定义 Conda 配置（留空自动识别，可在命令行覆盖）。
# CONDA_BASE 指向 Conda 主安装目录，不是模型虚拟环境目录。${变量:-默认值} 表示变量未设置或为空时用默认值，若调用命令前显式赋值则保留。这里空值交由公共环境脚本动态定位。
export CONDA_BASE="${CONDA_BASE:-}"
# CONDA_ENV_PREFIX 是已安装的模型环境绝对路径，可跨服务器覆盖；为空时根据 CONDA_BASE 与 ENV_NAME 生成。
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
# 模型环境名称默认 swin_unet；不是网络类名，只用于寻找 Conda 环境。
export ENV_NAME="${ENV_NAME:-swin_unet}"
# 参数详解（PROJECT_DIR）：项目根目录的绝对路径，是整个工程定位公共资源、配置及输出的基准。使用 BASH_SOURCE 读取脚本文件本身的位置，而非调用者执行命令时的工作目录。根目录启动器直接取脚本父目录，sh 子目录入口需要再上移一级。cd 与 pwd 的组合把相对路径转换成绝对路径。双引号保护目录中的空格及特殊字符；-- 防止目录名称被解释为命令参数。不要在这里硬编码某个服务器用户名。项目迁移到其他服务器时，只要上四级的资源目录仍然符合约定，就无需修改项目源代码。它本身并不代表数据文件夹，不能把项目根目录和共享资源根目录混为一谈。
# 以当前脚本所在位置推导项目根目录，而非假设调用者正处于根目录。BASH_SOURCE[0] 是当前文件，dirname 取目录，/.. 回到项目根。
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# 常用超参数集中在入口，允许命令行环境变量覆盖。
# 训练 batch size 默认24，对应作者推荐配置；它指每次前向与反向的切片数量，不是病例数。降低 batch 可减少激活显存，但还会触发 Python 内作者学习率缩放规则。
export BATCH_SIZE="${BATCH_SIZE:-24}"
# 每个种子训练的最大轮数，默认150；整个多种子队列是各自独立的150轮，不共享模型权重。
export MAX_EPOCHS="${MAX_EPOCHS:-150}"
# 请求初始学习率，默认0.05。batch 为12时 Python 会缩放为0.025，不能人为重复缩放。
export BASE_LR="${BASE_LR:-0.05}"
# 默认随机种子1234；队列在每次调用本脚本前单独覆盖 SEED。
export SEED="${SEED:-1234}"
# 数据加载并行 worker 数量；不是GPU数量。显存或主机资源紧张时可以减少。
export NUM_WORKERS="${NUM_WORKERS:-8}"
# 物理 GPU 编号采用 CUDA_VISIBLE_DEVICES；例如1表示 Python 内逻辑 cuda:0 对应物理GPU1。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# 最后一轮保存开关：0 不保存；1 正常结束后仅保存一次 last.pth。
# 1时训练正常结束保存最终轮动态命名权重；0时不保存。此开关与Top-N入榜独立。
export SAVE_LAST="${SAVE_LAST:-1}"
# 在线观察开关：0完全不读取12例，1每轮Dice观察；TopN开关为0时仅记录 best.pth。
# 控制每轮是否在12个完整测试病例上观察 Dice；它不是训练集或独立验证集。
export SYNAPSE_ONLINE_EVAL_ENABLED="${SYNAPSE_ONLINE_EVAL_ENABLED:-1}"
# 启用在线评价时，1保留动态Top-N，0走单份最佳权重路径。
export SYNAPSE_TOPK_ENABLED="${SYNAPSE_TOPK_ENABLED:-1}"
# N为榜单容量；默认6，百分比阈值0.0可改，例如80.0。排名依据未舍入Dice。
# 榜单保留最多6份候选，用户可设5等其他正整数。
export SYNAPSE_TOPK_SIZE="${SYNAPSE_TOPK_SIZE:-6}"
# Dice 门槛为百分制，75表示75%，不是0.75。门槛不影响梯度。
export SYNAPSE_TOPK_DICE_THRESHOLD="${SYNAPSE_TOPK_DICE_THRESHOLD:-0.0}"
# exec 替换当前脚本进程，不额外创建一层等待训练的 Shell；真正的后台任务由根脚本统一管理。
# exec 用实际 train.sh 替换当前 Shell，保留已 export 的环境变量；"$@" 将每个原始参数按独立参数传递。真正构造 Python 命令及后台管理在 train.sh。
exec bash "$PROJECT_DIR/train.sh" "$@"
