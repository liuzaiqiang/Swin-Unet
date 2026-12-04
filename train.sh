#!/usr/bin/env bash
# 从任何目录调用均以仓库根目录为项目锚点；不移动公共数据。
set -euo pipefail
# 最后一轮权重：0 不保存；1 全部轮次正常结束后仅保存一次 last.pth。
SAVE_LAST="${SAVE_LAST:-0}"
[[ "$SAVE_LAST" =~ ^[01]$ ]] || { echo 'SAVE_LAST must be 0 or 1' >&2; exit 2; }
# 参数详解（PROJECT_DIR）：项目根目录的绝对路径，是整个工程定位公共资源、配置及输出的基准。使用 BASH_SOURCE 读取脚本文件本身的位置，而非调用者执行命令时的工作目录。根目录启动器直接取脚本父目录，sh 子目录入口需要再上移一级。cd 与 pwd 的组合把相对路径转换成绝对路径。双引号保护目录中的空格及特殊字符；-- 防止目录名称被解释为命令参数。不要在这里硬编码某个服务器用户名。项目迁移到其他服务器时，只要上四级的资源目录仍然符合约定，就无需修改项目源代码。它本身并不代表数据文件夹，不能把项目根目录和共享资源根目录混为一谈。
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/background_job.bash"
# CONDA_BASE 是已经安装的 Conda 根目录，不是环境目录；每台服务器可分别在此修改或在调用前通过环境变量覆盖。使用 ${VAR-default} 保留显式传入值，空值会触发路径检查失败，防止误用系统 Python。默认沿用你给出的 /home/mlf/anaconda3；其他服务器例如 /root/miniconda3 可直接通过 CONDA_BASE 指定。脚本在预留目录、导入任何 Python 依赖及启动后台任务之前就初始化 Conda，确保实际使用的 Python、torch 与 CUDA 依赖属于目标环境。该过程不会重新创建、删除或修改已有虚拟环境，也不会影响其他终端中已运行的实验。后台任务继承激活后的环境。
CONDA_BASE="${CONDA_BASE-/home/mlf/anaconda3}"
# CONDA_ENV_PREFIX 是完整的 Conda 环境路径，默认随 base 路径变化并使用 swin_unet 名称。它可以位于其他磁盘，也可以使用任意实际名称，例如 /root/miniconda3/envs/my_swin。显式覆盖两项即可在不同服务器复用同一脚本。该环境必须事先存在且含 conda-meta 和可执行 Python；若缺失则立即停止，绝不自动回退到 base 或系统 Python。启动日志记录激活路径及实际解释器，便于核查训练配置与依赖版本。只有安装脚本负责创建新环境，训练及测试入口只激活已有环境。
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX-$CONDA_BASE/envs/swin_unet}"
source "$PROJECT_DIR/conda_env.bash"
activate_project_env
# SYNAPSE_ONLINE_EVAL_ENABLED=1 每轮用官方12例只读观察；0 完全不读取测试体数据，恢复论文时期固定轮次训练。它不控制反向传播，训练始终只在18例切片上更新。开启意味着测试集参与权重排名，属于观察性模型选择，不能声称榜单最优值是独立测试结果。冒烟测试强制关闭观察，避免调试访问测试数据。
SYNAPSE_ONLINE_EVAL_ENABLED="${SYNAPSE_ONLINE_EVAL_ENABLED:-1}"
# SYNAPSE_TOPK_ENABLED=1 启用两阶段 TopN；0 对应 EMCAD 单 best.pth 模式（仍需在线观察开启）。与 SAVE_LAST 独立；正式测试默认读取已启用保存的最后轮权重。
SYNAPSE_TOPK_ENABLED="${SYNAPSE_TOPK_ENABLED:-1}"
# SYNAPSE_TOPK_SIZE 指定榜单最多保留多少份候选权重，默认6与参考 EMCAD Shell 一致。榜单未满时达到门槛即可进入，满后须严格超过末位未舍入 Dice；同分不挤掉较早轮次。被淘汰的候选权重仅从本次新建实验目录删除，历史CSV与JSONL永久保留，不影响固定轮次权重。修改N不会改变梯度、优化器或学习率，仅影响保存和额外完整评价次数。
SYNAPSE_TOPK_SIZE="${SYNAPSE_TOPK_SIZE:-6}"
# SYNAPSE_TOPK_DICE_THRESHOLD 采用百分数而非0~1小数；默认0.0是针对 Swin-Unet 不预设 EMCAD 84.10% 门槛的工程决定。可设80.0表示至少80%。达到阈值为包含等号；榜单已满时仍需严格超过末位。阈值不能依据当前12例结果反复调整后将结果视为独立测试。
SYNAPSE_TOPK_DICE_THRESHOLD="${SYNAPSE_TOPK_DICE_THRESHOLD:-0.0}"
# VOLUME_PATH 为只读在线评价用完整病例目录，与正式测试共享上四级 data 路径；不是训练NPZ目录。
VOLUME_PATH="${VOLUME_PATH:-$PROJECT_DIR/../../../../data/Synapse/test_vol_h5}"
# 默认使用上述自动激活环境内的解释器；显式 PYTHON_BIN 可覆盖，请保证仍属于该环境。
# 参数详解（PYTHON_BIN）：实际执行训练、测试和轻量级路径预留的 Python 解释器，默认取当前 PATH 中的 python，所以启动任务之前应先 conda activate swin_unet。若服务器维护多个 Conda 环境，也可将此变量设为某个环境的 Python 绝对路径。不要将它指向 base 环境中的 Python，否则 torch、timm、numpy 等依赖可能加载错误。命令引用必须保持双引号，防止路径中空格产生参数截断。解释器能运行不等于 CUDA 可用；安装阶段仍需核对 torch 版本、CUDA runtime 及 GPU 的实际前后向。nohup 会继承启动时的环境变量和 PATH，退出 SSH 后不会重新激活其他 Conda 环境。
PYTHON_BIN="${PYTHON_BIN:-$CONDA_ENV_PREFIX/bin/python}"
# 默认权重与数据都从 Python 的上四级公共路径解析；这里不再拼接 train_npz。
# 参数详解（DATA_DIR）：实际数据目录，不是整个 data 根目录。训练脚本默认指向 Synapse/train_npz，其中每个 NPZ 是二维训练切片；测试脚本默认指向 Synapse/test_vol_h5，其中每个 H5 是一个完整病例的三维数组。两个目录不可互换，不能再次拼接 train_npz 或 test_vol_h5。默认从项目根目录向上四级后进入 data，和 EMCAD 共享同一份已预处理数据，无需复制。只有在服务器布局不同时才显式覆盖该值。读取过程必须保持原始图像与标签一一对应，不能修改公共文件。路径正确不代表病例划分正确，Python 还会核验官方病例名单、数组尺寸和标签范围。
DATA_DIR="${DATA_DIR:-$PROJECT_DIR/../../../../data/Synapse/train_npz}"
# 参数详解（LIST_DIR）：训练与测试使用的样本清单目录，包含 train.txt 和 test_vol.txt。它不是图像目录，也不是模型权重路径；清单中的病例或切片名称会被数据加载器与 DATA_DIR 拼接为具体文件名。当前恢复原作者的18例训练、12例测试协议，因此不再要求 val.txt，也不随机创建新的验证划分。程序将核对病例身份和清单哈希，避免训练与测试患者重叠或运行期间名单改变。不同模型做论文对比时应共享同一份清单，不要仅因为目录名称相同就假设划分相同。覆盖此参数后，必须确保两个列表仍属于官方18/12病例集合。
LIST_DIR="${LIST_DIR:-$PROJECT_DIR/../../../../data/Synapse/lists/lists_Synapse}"
# 参数详解（OUTPUT_ROOT）：项目私有的训练结果根目录，默认在 Swin-Unet 根目录的 model_pth 下。与共享的原始数据和预训练权重不同，训练产生的 checkpoint、配置及实验记录应隔离保存，不能覆盖上四级公共 pretrained_pth。启动时依据数据集、协议、编码器、输入尺寸、批大小、训练轮次、实际学习率及随机种子创建独立路径，并用微秒时间戳避免重名。冒烟测试另放 SMOKE_TEST 目录，不能被当作正式结果。显式设置此变量可以把大体积训练产物存到另一块磁盘，但不要多个实验共用最终运行目录。测试时必须指定具体运行目录，而不是只给该输出根目录。
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/model_pth}"
# 参数详解（CFG）：YACS 网络结构配置文件路径。默认选择官方提供的 swin_tiny_patch4_window7_224_lite.yaml，里面定义 embedding dimension、窗口大小、编码器深度及注意力头数等。它与训练超参数不是同一个概念：优化器实际由 trainer.py 构造，YAML 中遗留的分类任务配置不一定生效。网络配置变化可能改变参数张量形状，使预训练或完整 checkpoint 无法严格加载。训练时会保存实际合并后的配置，正式测试从训练快照恢复网络结构，而不是根据测试脚本随意重建。切勿仅为了提高对比模型指标而改动配置；若有必要变更，须重新训练并记录版本。
CFG="${CFG:-$PROJECT_DIR/configs/swin_tiny_patch4_window7_224_lite.yaml}"
# 采用原作者 README 的 batch=24、150 epoch、初始学习率0.05，而不是 EMCAD 的训练参数。
# 参数详解（BATCH_SIZE）：每一次优化器更新实际处理的训练切片数，默认24来自原作者 README，而非 EMCAD。Batch Size 越大通常显存占用越高，Swin 窗口注意力、中间激活和梯度都会随批大小增加。3090Ti 标称24GB并不代表一定能运行24张切片；须先用同等尺寸和同等批大小执行冒烟测试。原作者在非24且能被6整除时将学习率按 batch/24 缩放，例如12对应0.025、6对应0.0125。不要在发生OOM后静默缩小批大小，因为优化轨迹和更新次数都会变化。运行目录记录实际生效的学习率，方便将来回溯不同实验。
RUN_PURPOSE="${RUN_PURPOSE:-未填写}"
export RUN_PURPOSE
BATCH_SIZE="${BATCH_SIZE:-24}"
# 参数详解（MAX_EPOCHS）：完整遍历训练列表的次数，默认150与原作者启动说明一致。每轮包含多少 iteration 取决于2211条训练切片和批大小，最后不足一批的样本也可能参与优化。多训练几轮并不保证测试表现更好，必须在实验开始前确定轮次。当前采用原作者固定轮次保存策略，后半程按50轮间隔保存非最终轮的权重；最终轮仅由 SAVE_LAST 控制，保存时命名 last.pth。冒烟模式会把实际轮次限制为1且最多两批，不可用于正式对比。改变轮次也会改变 polynomial 学习率的衰减周期，所以需要将该参数与训练结果一起记录。
MAX_EPOCHS="${MAX_EPOCHS:-150}"
# 参数详解（BASE_LR）：学习率决定每次 SGD 根据梯度和动量更新参数的步幅，默认0.05对应作者批大小24的启动命令。它并非整个训练过程中恒定不变的值，trainer.py 按迭代数执行 polynomial 衰减，并保留作者的批大小缩放规则。需要区分脚本传入的初始值与经过缩放后的有效初始值；实验目录使用后者，终端启动命令则保留前者用于追溯。学习率过大可能导致损失震荡、数值溢出，过小则可能收敛缓慢。不要依据12例测试集的表现反复挑选学习率后再将最好结果宣称为独立测试。
BASE_LR="${BASE_LR:-0.05}"
# 参数详解（SEED）：控制 Python random、NumPy 和 PyTorch 随机过程的基础种子，默认1234与当前官方代码一致。它影响训练样本顺序、随机增强、部分网络权重初始化以及随机深度等行为，但固定 seed 不等于跨显卡、跨 CUDA 或跨 PyTorch 版本逐位一致。多个随机种子的实验应分别独立训练并保留目录，不能选取测试成绩最高的 seed 作为唯一报告结果。数据列表不由 seed 重新生成，官方18/12病例划分必须保持不变。路径与配置同时记录种子，方便重现实验及统计多次运行的均值和标准差。
SEED="${SEED:-1234}"
# 参数详解（NUM_WORKERS）：DataLoader 用于并行读取数据的工作进程数，默认8沿用原始训练器配置。它主要影响 CPU 预处理、数据增强及向 GPU 输送数据的速度，不是模型层数或显卡数量。较多 worker 可能占用较多主机内存、共享内存和文件描述符；学校容器若共享内存有限，可显式降低到2或0排查读取错误。0表示主进程同步读取，便于定位数据集异常。不要通过吞掉异常样本来改善速度。每个工作进程需要正确继承随机种子管理，且 NPZ/H5 必须及时关闭，避免数小时训练后资源泄漏。
NUM_WORKERS="${NUM_WORKERS:-8}"
# SMOKE_TEST=1：仅两个训练 batch 并在内存中重载权重；不读取12例测试数据；禁止混入正式实验目录。
# 参数详解（SMOKE_TEST）：训练前的有限步数工程验收开关，0表示按正式轮次训练，1表示最多两个训练批次、检查有限损失与梯度、确认至少一个参数更新并在内存中序列化及重载权重。它不是减少正式实验成本的超参数，也不能以两步训练的 Dice 判断模型优劣。冒烟模式不读取12例测试数据，避免调试过程使用测试反馈；产物独立存储并被正式测试入口拒绝。测试时应尽量采用正式计划的批大小，以排查真实显存需求。启动脚本仍为后台运行，要查看退出码和完整日志才能判断这次冒烟是否实际通过。
SMOKE_TEST="${SMOKE_TEST:-0}"
# 参数详解（CUDA_VISIBLE_DEVICES）：指定当前任务可见的物理 GPU 序号，默认0。对于双卡3090Ti服务器，可在启动前设为1使用第二张卡；Python 进程内部的 cuda:0 指的是可见列表中的第一张设备，不一定是物理编号0。该变量在导入 torch 之前设置并由 nohup 子进程继承。当前单卡训练接口不支持随意将两个编号传入后就声称使用多GPU分布式训练。使用 nvidia-smi 核对设备和显存占用，避免多个任务抢占同一张卡。显卡功率、驱动稳定性以及服务器重启不由该参数控制。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# 若给出预训练路径，则经 YACS opts 传给实际模型；缺失权重直接失败。
# PRETRAINED_WEIGHT：训练开始前加载的 Swin-T 分类预训练文件。它与训练完成后可选保存的 last.pth 是两种不同权重，前者从公开预训练模型初始化特征提取与对称解码层，后者包含当前医学分割任务优化后的全部模型参数。默认路径从项目根目录上四级进入 pretrained_pth/swin，与 Python config.py 的默认保持一致；若服务器实际目录不同，可通过环境变量显式指定绝对路径。不得为了方便而将其与 EMCAD 的 PVT 权重混用，也不应将缺失文件静默替换为随机初始化。文件名相同不代表内容一致，训练配置会记录其 SHA256，预训练加载过程需检查键名、张量形状和实际匹配参数。默认路径下缺文件时直接报错，不启动后台训练。
PRETRAINED_WEIGHT="${PRETRAINED_WEIGHT:-$PROJECT_DIR/../../../../pretrained_pth/swin/swin_tiny_patch4_window7_224.pth}"
[[ -f "$PRETRAINED_WEIGHT" ]] || { report_preflight_failure pretrained_deserialize "$PRETRAINED_WEIGHT" "Missing pretrained weight"; exit 1; }
opts=(--opts MODEL.PRETRAIN_CKPT "$PRETRAINED_WEIGHT")
if [[ "$SMOKE_TEST" == 1 ]]; then opts=(--smoke_test "${opts[@]}"); elif [[ "$SMOKE_TEST" != 0 ]]; then echo 'SMOKE_TEST must be 0 or 1' >&2; exit 2; fi
# 启动前预留实验目录：实际学习率和冒烟 epoch 与 Python 使用同一规则。
command -v "$PYTHON_BIN" >/dev/null
[[ -f "$CFG" ]] || { report_preflight_failure yaml_read "$CFG" "Missing config"; exit 1; }
# 参数详解（RUN_DIR）：一次训练实验的唯一运行目录。训练启动器在 Python 正式启动前预留这个目录，按照实际生效超参数建立层级；测试启动器要求用户指定已经训练完成的准确目录，并从其中读取 config.json 和最终轮次权重。不要仅提供 model_pth 根目录或自动寻找最新文件，因为那可能对应不同 seed、训练配置或冒烟实验。训练和测试的 PID、退出状态都与具体运行目录关联。每次测试还会在其下创建独立结果目录以防覆盖。启动器打印 RUN_OUTPUT 后，可用该绝对路径追溯权重、日志和样本清单。
RUN_DIR="$("$PYTHON_BIN" project_paths.py --output_dir "$OUTPUT_ROOT" --batch_size "$BATCH_SIZE" --max_epochs "$MAX_EPOCHS" --base_lr "$BASE_LR" --seed "$SEED" --smoke_test "$SMOKE_TEST" --synapse_online_eval_enabled "$SYNAPSE_ONLINE_EVAL_ENABLED" --synapse_topk_enabled "$SYNAPSE_TOPK_ENABLED" --synapse_topk_size "$SYNAPSE_TOPK_SIZE" --synapse_topk_dice_threshold "$SYNAPSE_TOPK_DICE_THRESHOLD")"
# 与 EMCAD 一致：训练终端完整日志集中到项目根目录 logs，PID 随权重目录。
LOG_DIR="$PROJECT_DIR/logs"
mkdir -p -- "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_Synapse_swin_tiny_lite_img224_bs${BATCH_SIZE}_seed${SEED}_lr${BASE_LR}_ep${MAX_EPOCHS}_smoke${SMOKE_TEST}_$(basename "$RUN_DIR").log"
printf '%s\n' "$LOG_FILE" > "$RUN_DIR/launcher_log_path.txt"
launch_background "$LOG_FILE" "$RUN_DIR" "$PYTHON_BIN" -u train.py --dataset Synapse --cfg "$CFG" --root_path "$DATA_DIR" --list_dir "$LIST_DIR" --output_dir "$OUTPUT_ROOT" --run_dir "$RUN_DIR" --num_classes 9 --img_size 224 --max_epochs "$MAX_EPOCHS" --base_lr "$BASE_LR" --batch_size "$BATCH_SIZE" --seed "$SEED" --num_workers "$NUM_WORKERS" --save_last "$SAVE_LAST" --volume_path "$VOLUME_PATH" --synapse_online_eval_enabled "$SYNAPSE_ONLINE_EVAL_ENABLED" --synapse_topk_enabled "$SYNAPSE_TOPK_ENABLED" --synapse_topk_size "$SYNAPSE_TOPK_SIZE" --synapse_topk_dice_threshold "$SYNAPSE_TOPK_DICE_THRESHOLD" "${opts[@]}"
