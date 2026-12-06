#!/usr/bin/env bash
# 必须显式传入已训练的唯一 Run 目录，防止自动选错权重。
# 严格模式防止准备失败后继续启动测试。
set -euo pipefail
# 本脚本不接受任意位置参数；支持 --help，其余配置通过环境变量传入。
if (( $# )); then
    # 示例通过显式 CHECKPOINT 指定任意 Top-N、Best 或 Last 权重，并控制显卡及PNG。
    echo 'Usage: CHECKPOINT=/absolute/path/file.pth CUDA_VISIBLE_DEVICES=0 SAVE_PNG=0 bash sh/start_test_synapse.sh' >&2
    # 也可传训练目录，让 checkpoint_policy 按索引选择最终轮权重。
    echo 'Or: RUN_DIR=/absolute/training/run bash sh/start_test_synapse.sh (uses final checkpoint)' >&2
    # 列出可覆盖的环境路径、数据路径和导出选项。
    echo 'Optional environment variables: CONDA_BASE CONDA_ENV_PREFIX DATA_DIR LIST_DIR SAVE_PNG SAVE_PREDICTION' >&2
    if [[ $# == 1 && ( "$1" == --help || "$1" == -h ) ]]; then exit 0; fi
    echo '[ERROR] Unsupported positional arguments; use the environment variables above.' >&2
    exit 2
fi
# 参数详解（PROJECT_DIR）：项目根目录的绝对路径，是整个工程定位公共资源、配置及输出的基准。使用 BASH_SOURCE 读取脚本文件本身的位置，而非调用者执行命令时的工作目录。根目录启动器直接取脚本父目录，sh 子目录入口需要再上移一级。cd 与 pwd 的组合把相对路径转换成绝对路径。双引号保护目录中的空格及特殊字符；-- 防止目录名称被解释为命令参数。不要在这里硬编码某个服务器用户名。项目迁移到其他服务器时，只要上四级的资源目录仍然符合约定，就无需修改项目源代码。它本身并不代表数据文件夹，不能把项目根目录和共享资源根目录混为一谈。
# 根据 test.sh 自身位置确定项目根目录。
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# 切换项目目录，确保 Python 导入及相对路径一致。
cd "$PROJECT_DIR"
# 载入后台监督、日志和预检失败记录函数。
source "$PROJECT_DIR/background_job.bash"
# 自定义 Conda 路径，留空自动识别；默认环境为实际 base/envs/swin_unet。
# 保留显式 Conda 主目录。
CONDA_BASE="${CONDA_BASE:-}"
# 保留显式模型环境路径。
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
# 默认环境名称为 swin_unet。
ENV_NAME="${ENV_NAME:-swin_unet}"
# 读取共用 Conda 路径解析工具。
source "$PROJECT_DIR/conda_env.bash"
# 激活并校验实际环境，避免在 base 中运行。
activate_project_env
# 参数详解（PYTHON_BIN）：实际执行训练、测试和轻量级路径预留的 Python 解释器，默认取当前 PATH 中的 python，所以启动任务之前应先 conda activate swin_unet。若服务器维护多个 Conda 环境，也可将此变量设为某个环境的 Python 绝对路径。不要将它指向 base 环境中的 Python，否则 torch、timm、numpy 等依赖可能加载错误。命令引用必须保持双引号，防止路径中空格产生参数截断。解释器能运行不等于 CUDA 可用；安装阶段仍需核对 torch 版本、CUDA runtime 及 GPU 的实际前后向。nohup 会继承启动时的环境变量和 PATH，退出 SSH 后不会重新激活其他 Conda 环境。
# 直接采用目标环境 Python 路径，而不是随意使用系统 python。
PYTHON_BIN="${PYTHON_BIN:-$CONDA_ENV_PREFIX/bin/python}"
# 参数详解（RUN_DIR）：一次训练实验的唯一运行目录。训练启动器在 Python 正式启动前预留这个目录，按照实际生效超参数建立层级；测试启动器要求用户指定已经训练完成的准确目录，并从其中读取 config.json 和最终轮次权重。不要仅提供 model_pth 根目录或自动寻找最新文件，因为那可能对应不同 seed、训练配置或冒烟实验。训练和测试的 PID、退出状态都与具体运行目录关联。每次测试还会在其下创建独立结果目录以防覆盖。启动器打印 RUN_OUTPUT 后，可用该绝对路径追溯权重、日志和样本清单。
# 只传 CHECKPOINT 即可自动读取同目录 config.json；兼容旧 RUN_DIR 方式。
# CHECKPOINT 可以是训练产生的动态文件名，未指定时必须提供 RUN_DIR。
CHECKPOINT="${CHECKPOINT:-}"
# 显式 checkpoint 优先，下面从其实际路径推导训练目录。
if [[ -n "$CHECKPOINT" ]]; then
    # 文件不存在即记录具体路径并终止，不自动回退到其他权重。
    [[ -f "$CHECKPOINT" ]] || { report_preflight_failure checkpoint_deserialize "$CHECKPOINT" "Missing checkpoint; set CHECKPOINT=/absolute/path/file.pth"; exit 2; }
    # 将路径规范化为绝对路径，避免调用目录差异。
    CHECKPOINT="$(realpath -- "$CHECKPOINT")"
    # 若用户同时给定 RUN_DIR，必须与指定权重父目录相同，防止读取错误 config.json。
    if [[ -n "${RUN_DIR:-}" && "$(realpath -m -- "$RUN_DIR")" != "$(dirname -- "$CHECKPOINT")" ]]; then
        echo '[ERROR] RUN_DIR must be the checkpoint parent containing config.json' >&2; exit 2
    fi
    # 权重父目录就是对应的训练配置目录。
    RUN_DIR="$(dirname -- "$CHECKPOINT")"
else
    # 没有显式权重时要求 RUN_DIR 非空，由 Python 权重策略选择最终轮。
    : "${RUN_DIR:?Set CHECKPOINT=/absolute/path/file.pth or RUN_DIR=/training/run}"
fi
# 参数详解（DATA_DIR）：实际数据目录，不是整个 data 根目录。训练脚本默认指向 Synapse/train_npz，其中每个 NPZ 是二维训练切片；测试脚本默认指向 Synapse/test_vol_h5，其中每个 H5 是一个完整病例的三维数组。两个目录不可互换，不能再次拼接 train_npz 或 test_vol_h5。默认从项目根目录向上四级后进入 data，和 EMCAD 共享同一份已预处理数据，无需复制。只有在服务器布局不同时才显式覆盖该值。读取过程必须保持原始图像与标签一一对应，不能修改公共文件。路径正确不代表病例划分正确，Python 还会核验官方病例名单、数组尺寸和标签范围。
# 独立测试加载 test_vol_h5 完整病例，而非训练切片目录。
DATA_DIR="${DATA_DIR:-$PROJECT_DIR/../../../../data/Synapse/test_vol_h5}"
# 参数详解（LIST_DIR）：训练与测试使用的样本清单目录，包含 train.txt 和 test_vol.txt。它不是图像目录，也不是模型权重路径；清单中的病例或切片名称会被数据加载器与 DATA_DIR 拼接为具体文件名。当前恢复原作者的18例训练、12例测试协议，因此不再要求 val.txt，也不随机创建新的验证划分。程序将核对病例身份和清单哈希，避免训练与测试患者重叠或运行期间名单改变。不同模型做论文对比时应共享同一份清单，不要仅因为目录名称相同就假设划分相同。覆盖此参数后，必须确保两个列表仍属于官方18/12病例集合。
# 训练、测试清单都保留，用于验证当前划分与原训练记录一致。
LIST_DIR="${LIST_DIR:-$PROJECT_DIR/../../../../data/Synapse/lists/lists_Synapse}"
# 参数详解（CFG）：YACS 网络结构配置文件路径。默认选择官方提供的 swin_tiny_patch4_window7_224_lite.yaml，里面定义 embedding dimension、窗口大小、编码器深度及注意力头数等。它与训练超参数不是同一个概念：优化器实际由 trainer.py 构造，YAML 中遗留的分类任务配置不一定生效。网络配置变化可能改变参数张量形状，使预训练或完整 checkpoint 无法严格加载。训练时会保存实际合并后的配置，正式测试从训练快照恢复网络结构，而不是根据测试脚本随意重建。切勿仅为了提高对比模型指标而改动配置；若有必要变更，须重新训练并记录版本。
# 保留默认 YAML 参数入口，但 test.py 从训练 config.json 恢复实际模型配置。
CFG="${CFG:-$PROJECT_DIR/configs/swin_tiny_patch4_window7_224_lite.yaml}"
# 参数详解（CUDA_VISIBLE_DEVICES）：指定当前任务可见的物理 GPU 序号，默认0。对于双卡3090Ti服务器，可在启动前设为1使用第二张卡；Python 进程内部的 cuda:0 指的是可见列表中的第一张设备，不一定是物理编号0。该变量在导入 torch 之前设置并由 nohup 子进程继承。当前单卡训练接口不支持随意将两个编号传入后就声称使用多GPU分布式训练。使用 nvidia-smi 核对设备和显存占用，避免多个任务抢占同一张卡。显卡功率、驱动稳定性以及服务器重启不由该参数控制。
# 选定物理显卡，例如 CUDA_VISIBLE_DEVICES=1。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# 默认严格加载 config.json 指定的最终轮次权重；不根据测试集指标挑选权重。
# CHECKPOINT：可选的完整分割模型权重路径。默认留空，由指定 RUN_DIR 下的 config.json 读取实际训练轮次，新运行 SAVE_LAST=1 选择 last.pth，SAVE_LAST=0 必须显式指定 CHECKPOINT；旧运行仍读取 epoch_{max_epochs-1}.pth。它不是分类预训练文件，也不应自动搜索最近生成或测试Dice最高的权重。显式设置仅用于预先约定的检查点评价、复现核对等场景，不能依据12例测试集的反馈挑选权重后报告为无偏结果。测试时使用训练配置恢复模型结构并严格加载参数，以防通道数、类别数及网络配置不匹配。任何指定权重都应与 RUN_DIR 中的训练配置一致，旧协议和冒烟产物不能用于当前正式评价。
# 实验用途文本随启动日志保存，不影响模型。
RUN_PURPOSE="${RUN_PURPOSE:-未填写}"
export RUN_PURPOSE
CHECKPOINT="${CHECKPOINT:-}"
# 初始化可选命令行参数数组，避免拼接字符串导致引用错误。
opts=()
# 只有显式 CHECKPOINT 非空才传 --checkpoint。
if [[ -n "$CHECKPOINT" ]]; then opts=(--checkpoint "$CHECKPOINT"); fi
# SAVE_PNG=1 时使用 EMCAD 同款 overlay 函数；默认仅保存无损预测避免磁盘开销。
# 参数详解（SAVE_PNG）：是否额外生成彩色预测与真值叠加图片，0默认只保存无损NPZ，1使用与指定 EMCAD 分支相同的 overlay 函数、颜色字典、透明度和DPI。这个选项只控制磁盘输出，不应改变参与指标计算的类别掩膜。全病例逐切片绘制300DPI会消耗CPU时间和磁盘空间，若仅需要论文少数样本可先保存无损预测再离线渲染。应使用相同病例ID、切片ID及器官颜色比较各模型。绘图后必须关闭 Matplotlib figure，防止大量切片持续占用内存。不能为了美观额外修改预测边界。
# PNG 默认关闭；只计算指标可避免高成本逐切片绘图。
SAVE_PNG="${SAVE_PNG:-0}"
# SAVE_PNG=1 时传 --save_png，其他非法值拒绝。
if [[ "$SAVE_PNG" == 1 ]]; then opts+=(--save_png); elif [[ "$SAVE_PNG" != 0 ]]; then echo 'SAVE_PNG must be 0 or 1' >&2; exit 2; fi
# 启动前校验训练目录和指定权重；每次测试都创建独立输出目录。
# 确认 Python 可执行后再继续路径解析。
command -v "$PYTHON_BIN" >/dev/null
# 参数详解（RUN_DIR）：一次训练实验的唯一运行目录。训练启动器在 Python 正式启动前预留这个目录，按照实际生效超参数建立层级；测试启动器要求用户指定已经训练完成的准确目录，并从其中读取 config.json 和最终轮次权重。不要仅提供 model_pth 根目录或自动寻找最新文件，因为那可能对应不同 seed、训练配置或冒烟实验。训练和测试的 PID、退出状态都与具体运行目录关联。每次测试还会在其下创建独立结果目录以防覆盖。启动器打印 RUN_OUTPUT 后，可用该绝对路径追溯权重、日志和样本清单。
# 保存原始请求的训练目录，便于出错时显示用户输入。
REQUESTED_RUN_DIR="$RUN_DIR"
# 将训练目录转为实际绝对路径。
RUN_DIR="$(cd -- "$REQUESTED_RUN_DIR" && pwd)" || { report_preflight_failure training_run "$REQUESTED_RUN_DIR" "Cannot access training run directory"; exit 1; }
# 训练配置必须存在，模型结构与权重需要匹配。
[[ -f "$RUN_DIR/config.json" ]] || { report_preflight_failure training_config_json "$RUN_DIR/config.json" "Missing training config"; exit 1; }
# 调用 checkpoint_policy 解析最终权重；新版本读取 last.json，兼容历史 last.pth。SAVE_LAST=0 时必须显式指定候选权重。
RESOLVED_CHECKPOINT="$("$PYTHON_BIN" "$PROJECT_DIR/checkpoint_policy.py" "$RUN_DIR" "$CHECKPOINT")" || { report_preflight_failure training_config_json "$RUN_DIR/config.json" "Cannot resolve checkpoint; inspect terminal traceback (SAVE_LAST=0 requires explicit CHECKPOINT)"; exit 1; }
# 确认解析出的权重真实存在。
[[ -f "$RESOLVED_CHECKPOINT" ]] || { report_preflight_failure checkpoint_deserialize "$RESOLVED_CHECKPOINT" "Missing checkpoint"; exit 1; }
# 检查完整 H5 数据目录存在。
[[ -d "$DATA_DIR" ]] || { report_preflight_failure test_vol "$DATA_DIR" "Missing Synapse H5 directory"; exit 2; }
# 确认两个官方划分文件存在，Python 还会核对具体病例及哈希。
[[ -f "$LIST_DIR/train.txt" && -f "$LIST_DIR/test_vol.txt" ]] || { report_preflight_failure split_manifest "$LIST_DIR" "Missing train.txt or test_vol.txt"; exit 2; }
# SAVE_PREDICTION 控制是否保存压缩预测结果，默认1；不决定是否计算指标。
SAVE_PREDICTION="${SAVE_PREDICTION:-1}"
# case 根据0/1设置可选参数，非法值直接终止。
case "$SAVE_PREDICTION" in
    # 保存预测时加入 --save_prediction。
    1) opts+=(--save_prediction) ;;
    # 关闭预测保存不增加该参数。
    0) ;;
    *) echo '[ERROR] SAVE_PREDICTION must be 0 or 1' >&2; exit 2 ;;
esac
# 在训练目录下创建 test 父目录，保持测试结果与权重关联。
mkdir -p -- "$RUN_DIR/test"
# 使用时间戳与 mktemp 随机后缀创建独立子目录，不覆盖历史测试。
RESULT_DIR="$(mktemp -d "$RUN_DIR/test/$(date +%Y%m%d%H%M%S)_XXXXXX")"
# 启动器日志记录整个测试过程的标准输出和错误。
LOG_FILE="$RESULT_DIR/test.log"
# 将已校验的权重目录、数据路径、结果目录与可选导出参数传给 test.py。实际模型配置由训练记录恢复，测试不需要重复赋值 batch、epoch或学习率；后台监督器记录真实 PID 和退出状态。
launch_background "$LOG_FILE" "$RESULT_DIR" "$PYTHON_BIN" -u test.py --dataset Synapse --cfg "$CFG" --root_path "$DATA_DIR" --list_dir "$LIST_DIR" --output_dir "$RUN_DIR" --result_dir "$RESULT_DIR" "${opts[@]}"
