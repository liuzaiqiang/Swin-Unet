# 当前运行手册（18/12 作者协议）
原论文与2021年原始 trainer.py 没有独立验证训练过程，当前默认不再要求 val.txt，使用18训练病例、12测试病例和固定最终轮次权重。旧三划分实验不兼容，保留历史产物。未在真实GPU环境验收。
```bash
bash sh/install_swin_unet.sh
# 安装任务结束、job.exit_code=0 后：
conda activate "$(conda info --base)/envs/swin_unet"
SMOKE_TEST=1 bash sh/start_train_synapse.sh
# 完整验收后才正式运行：
bash sh/start_train_synapse.sh
RUN_DIR=/实际训练目录 SAVE_PNG=1 bash sh/start_test_synapse.sh
```
根目录 train.sh/test.sh 是等价入口。所有六个 .sh 默认后台运行。新训练默认 SAVE_LAST=1，保存最终轮；SAVE_LAST=1 时在正常完成后仅保存一次 last.pth，测试默认读取该文件。旧运行（config.json 无 save_last）仍读取 epoch_{max_epochs-1}.pth。不要用12例挑选最佳权重。SMOKE_TEST 不读取测试数据，仅训练2个batch和内存重载。无独立 validate 命令，因为没有独立验证集；12例通过测试入口进行评价。
公共路径以项目根目录向上四级为锚点；数据 data/Synapse/train_npz、test_vol_h5、lists/lists_Synapse，预训练 pretrained_pth/swin/swin_tiny_patch4_window7_224.pth。可用 DATA_DIR/LIST_DIR/PRETRAINED_WEIGHT 显式覆盖。输出 model_pth 为项目私有，正式测试需指定 RUN_DIR。
日志集中 logs/，PID/退出码在运行目录。tail -f 启动时打印的 LOG_FILE。job.exit_code=0 只表示程序正常退出。所有真实GPU/数据、环境安装均待验收。

训练Shell会显式解析并检查默认 PRETRAINED_WEIGHT 文件（项目上四级），Python 默认仍一致。新增 [模型中文学习手册](SWIN_UNET_LEARNING_GUIDE.md)，27节，6790个汉字（不含英文及标点）。

## 在线 TopN（新需求覆盖此前“不在线观察”描述）
默认每轮训练后只读完整12病例 Dice；符合阈值和排名才重新评价 Dice/HD95，权重名 epoch_001_dice_XX.XX_hd95_XX.XX.pth（轮次从1开始，Dice百分数，HD95网格单位）。Dice/HD95 空掩膜使用原作者规则；ASSD 缺失表面保留 nan/JSON null；ASSD是对称平均表面距离。榜单记录 validation_metrics.csv、synapse_topk_history.csv/.jsonl、synapse_topk_manifest.json。SYNAPSE_ONLINE_EVAL_ENABLED=0 完全关闭在线测试；SYNAPSE_TOPK_ENABLED=0 在线仅保存 best.pth；N默认6，阈值默认0（不同于 EMCAD 84.10）。非最终轮固定间隔权重保留；最终权重由 SAVE_LAST 控制，显式 CHECKPOINT 可读取候选。测试集不更新参数，但用于榜单筛选仍属于测试驱动模型选择，不是独立无偏测试。建议论文固定最终权重或独立外部测试。冒烟自动关闭观察。
训练测试前自动激活 CONDA_BASE（自动识别）及 CONDA_ENV_PREFIX（默认实际base下envs/swin_unet），均可通过环境变量覆盖。安装入口仍负责创建环境，不激活尚未创建的环境。

两份 sh/start_*_synapse.sh 的文件顶部也暴露 Conda 配置（训练入口另有 TopN 四项开关）；它们导出变量再委托根脚本。建议直接编辑常用的 sh/ 入口或命令行覆盖，不要分别维护两份不同默认值。正式测试计算四指标；在线候选仅计算 Dice/HD95，共享原作者 Dice/HD95 口径。恢复 Swin-Unet 原作者单侧空掩膜约定；跨模型比较需明确统一评价器。旧榜单采用不同规则，不可直接比较。新增 synapse_evaluation_timing.csv。

## 数据集范围（明确限制）
当前分支支持 Synapse 和 ColonDB。原有 Synapse 专用训练器、18/12 协议和在线评价完全保留；ColonDB 使用独立入口和 train/val/test 固定划分，详见下文。ACDC 虽为原论文数据集，但当前分支仍未适配。

## 多种子串行队列（Synapse / ColonDB）
参考 EMCAD 的 sh/run_seed_queue.sh，默认只训练，整个队列后台运行。以下 Synapse 示例仍然有效；ColonDB 示例见下方。
```bash
bash sh/run_seed_queue.sh synapse 2222 3407 5678
SAVE_LAST=1 TEST_AFTER_TRAIN=1 bash sh/run_seed_queue.sh synapse 2222 3407 5678
CONTINUE_ON_ERROR=1 bash sh/run_seed_queue.sh synapse 2222 3407 5678
SMOKE_TEST=1 bash sh/run_seed_queue.sh synapse 2222 3407
```
同一队列中的训练、可选测试严格串行。其他环境变量沿用单次入口（CONDA_BASE、CONDA_ENV_PREFIX、CUDA_VISIBLE_DEVICES、BATCH_SIZE、MAX_EPOCHS、BASE_LR、SYNAPSE_TOPK_SIZE等），仅SEED按列表变化。每个训练新建模型和独立运行目录、TopN榜单。TEST_AFTER_TRAIN=1 在每次成功训练后测试本次固定最终权重，不自动选择TopN第一名，冒烟模式禁止此选项。默认失败停止；CONTINUE_ON_ERROR=1 仅在已确认退出后继续，退出状态未知一律停止。全部完成但存在失败时队列退出1。
队列目录 logs/seed_queue_synapse_时间戳_随机后缀/；queue.log 是调度日志，status.tsv 记录各阶段seed、状态、准确运行目录和日志，job.pid 是队列实际进程，job.exit_code 是队列最终状态。run_<秒级启动时间>_seed_<值>/train 与 test 下有精确回执，status.tsv 使用 run_timestamp 列。正常终止：kill -TERM "$(cat /实际队列目录/job.pid)"；不要用 SIGKILL，否则可能遗留子进程。单次启动仍默认后台提交后返回；队列内部使用 JOB_WAIT_FOR_EXIT=1 等待监控子进程，不通过日志猜测PID或查找最新权重。不建议在同卡另外启动其他队列；本脚本只保证本队列内串行。

取消同卡不同队列的互斥；每个队列内部仍串行，用户自行管理显存。

允许重复随机种子，例如 `bash sh/run_seed_queue.sh synapse 2222 2222 3407 2222` 将原样串行执行四次，不去重。每次都从独立模型初始化开始，使用秒级实际启动时间戳区分训练输出，队列回执以 run_20261204_083000_seed_2222、run_20261204_113000_seed_2222 等区分（示例时间）；自动测试使用同一队列项对应的训练回执，不会读取前一次相同 seed 的权重。原有非负整数及 uint32 范围检查不变。

训练权重目录时间戳格式为 YYYYMMDDHHMMSS；队列每项回执为 run_YYYYMMDD_HHMMSS_seed_值。上一项结束后才读取服务器当前时间。仅同秒且目标目录已存在时等待下一秒，不添加运行序号，不覆盖旧目录。队列总日志目录、测试结果目录原有唯一后缀不变，以保持独立启动的安全性。

## 启动参数与实验追溯
单次训练、测试及队列的后台工具在启动前逐项打印允许列表内的参数及完整命令，原样保存到运行目录 launch_parameters.log 和独立后台日志（不转储整个环境变量）。训练 config.json 保留兼容字段，新增 requested_args（请求参数）、runtime_environment（Git提交/分支/已跟踪文件修改状态、Python/依赖、GPU、CUDA/cuDNN、主机、时间、命令），原 args 为实际修正后的参数。training_runtime.json 记录真正使用的优化器默认值、损失权重、实际迭代数、批量、学习率策略、参数数量。train.log 增加每轮最终学习率和训练耗时。测试结果目录 test_config.json 保存训练配置路径及SHA256、训练参数、实际测试参数、所用权重路径/大小/SHA256、模型配置与环境，明确区分固定最终权重和显式权重。原有TopN历史、逐病例CSV、PID、退出码及目录结构不变。Git状态仅检查已跟踪文件；数据哈希仍是划分清单而不是全部影像内容，不能据此证明整套数据逐字节相同。

## 文件加载状态
FILE_LOAD_OK 在对应读入、解析、校验或参数载入步骤真正完成后记录；FILE_LOAD_FAIL 带准确路径、异常类型和原因并原样抛出；FILE_LOAD_WARNING 用于旧格式预训练未匹配任何参数等不能宣称成功的情况。预训练区分 pretrained_deserialize 与 pretrained_apply（标准格式含匹配参数元素数、覆盖率、缺失/额外键数）；正式权重 strict=True；配置、清单、冒烟重载也记录。每个影像文件首次在主进程收到已验证样本时记录一行（train NPZ / test H5），同一训练进程内跨epoch、worker和TopN两次评价去重；未实际消费的预取样本不宣称加载成功。早期配置日志由nohup捕获并在创建独立Python日志后复制。启动脚本预检缺失权重/配置时写入 logs/launch_failure_*.log。只做诊断，不新增影像读取或模型推理。

## 最后一轮权重开关
`SAVE_LAST=0 bash sh/start_train_synapse.sh`不生成 last.pth 或最终轮的固定 epoch 文件；`SAVE_LAST=1 bash sh/start_train_synapse.sh`（默认）只在全部轮次正常完成后写入一次 last.pth。best/TopN 及非最终轮原作者间隔权重独立保留，若最后轮满足榜单条件仍可能产生榜单文件。启动参数写入 config.json，日志记录 LAST_CHECKPOINT_SAVED 或 LAST_CHECKPOINT_SKIPPED。异常中断不会进入最后保存分支。队列自动测试必须设置 SAVE_LAST=1；否则启动前报错。若关闭最后保存，独立测试必须显式指定 CHECKPOINT，不自动选择 best/TopN。冒烟重载使用内存，不额外落盘；开启 SAVE_LAST 时其 last.pth 仅在隔离的冒烟目录生成。

## 多服务器安装环境
安装入口 sh/install_swin_unet.sh 顶部提供 CONDA_BASE、CONDA_ENV_PREFIX、ENV_NAME、TORCH_INDEX、PIP_INDEX_URL、CONDA_MIRROR 和 CUDA_VISIBLE_DEVICES。两条路径留空时按 CONDA_EXE、PATH 中 conda、常见安装目录自动寻找已有 base，并默认使用 base/envs/swin_unet。可先执行 `bash sh/install_swin_unet.sh --resolve-only`，不安装任何包。自定义示例：`CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/data/envs/swin_unet bash sh/install_swin_unet.sh`；训练、测试、队列同样传递这两个变量，或在各自入口顶部配置。已存在目标目录拒绝覆盖。安装使用 nohup，查看打印的 LOG_FILE、job.pid、job.exit_code；成功后输出 conda-paths.txt、pip-freeze.txt、conda-explicit.txt。阶段日志保存在 sh/logs 的本次安装目录。默认 Python3.9、torch1.13.1+cu117、torchvision0.14.1+cu117 是当前代码兼容候选，不是作者明确锁定版本。真实GPU、数据及预训练验收待服务器执行。


## 2026-12-06 更新
- 单次测试可用 `CHECKPOINT=/absolute/path/epoch_210_dice_84.23_hd95_18.45.pth bash sh/start_test_synapse.sh`，自动定位同级 config.json，输出仍在权重目录 test/ 下。
- train.log 与 epoch_metrics.csv 记录每轮总耗时、显存及损失；不再记录每批 TensorBoard 曲线和图像。首次实际前向记录阶段；model_complexity.json 中作者 FLOPs 不是全网络 FLOPs。
- 默认每轮 Dice，入榜候选才额外计算 HD95（不计算 IoU/ASSD）；最终测试日志列出病例、器官、汇总。
- 当时仅适配 Synapse；2026-12-22 新增 ColonDB 独立入口。

正式测试可加 SAVE_PREDICTION=0 SAVE_PNG=0 只计算指标，避免保存影像；日志输出切片推理进度、指标计算与保存阶段，test_summary.json 保存总体及逐器官结果。


## 2026-12-22：ColonDB 独立适配

原作者 README 列出 Synapse 和 ACDC，未提供 ColonDB 协议。本项目为 EMCAD 改进论文的可视化对比补充 ColonDB；网络/块、预训练镜像映射、Synapse 文件均不更改。训练只读取固定 train 和 val，验证集选择 best.pth 和 Top-N；测试不参与训练、阈值和模型选择。不自动划分、不复制数据。采用同一 EMCAD 研究分支的目录约定、RGB ImageNet 归一化、0/1 掩膜、原图尺寸评价和默认逐图概率 min-max 后 0.5 阈值（POLYP_MINMAX=0 可采用固定概率阈值；跨模型须统一）。Pillow 插值与增强在实现上不完全等同于 EMCAD/OpenCV；仅使用同步随机旋转/翻转，标签最近邻。Swin-T 仍为 224×224，输出两个类别 logits；原作者 SGD(momentum=.9, weight_decay=.0001)、0.4 CE + 0.6 Dice、poly LR；ColonDB 默认实际初始 LR=.01、batch=8、epochs=150、augmentation=1 是适配起点，不是原作者发表的 ColonDB 参数。不自动缩放 ColonDB 的 LR。

目录：
```
data/polyp/target/ColonDB/{train,val,test}/{images,masks}
```
以项目根上四级为共同根，DATA_ROOT 指向包含 ColonDB 的 target，DATA_DIR 可以直接覆盖为 ColonDB 根。图像和掩膜严格按不区分大小写的 stem 配对；不同划分 stem 重叠时报错。训练只检查 train/val，独立 test 再检查 test 与 train/val 的交叉以及权重中保存的 train/val 文件名清单指纹。清单不是图像内容哈希，仍需确保跨划分无重复帧或患者泄漏。测试需要准备好的三个划分以完成防泄漏核验。

```bash
CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/swin_unet CUDA_VISIBLE_DEVICES=0 \
DATA_ROOT="$(realpath ../../../../data/polyp/target)" PRETRAINED_WEIGHT="$(realpath ../../../../pretrained_pth/swin/swin_tiny_patch4_window7_224.pth)" \
IMG_SIZE=224 BATCH_SIZE=8 MAX_EPOCHS=150 BASE_LR=0.01 NUM_WORKERS=8 AUGMENTATION=1 \
TOPK_SIZE=6 TOPK_DICE_THRESHOLD=0 SAVE_LAST=1 POLYP_MINMAX=1 THRESHOLD=0.5 \
TEST_AFTER_TRAIN=0 bash sh/run_seed_queue.sh colondb 2222 3407 5678

CHECKPOINT=/absolute/path/to/best.pth SPLIT=val CUDA_VISIBLE_DEVICES=0 SAVE_PNG=1 bash sh/start_test_colondb.sh
CHECKPOINT=/absolute/path/to/best.pth SPLIT=test CUDA_VISIBLE_DEVICES=0 SAVE_PNG=1 bash sh/start_test_colondb.sh
```

单次训练：相同环境变量，SEED=2222 bash sh/start_train_colondb.sh。队列 TEST_AFTER_TRAIN=1 按原队列契约自动测试 last.pth（要求 SAVE_LAST=1）；如需按验证集 best.pth 做论文测试，建议训练队列完成后显式传入各 seed 的 best.pth，勿以 test 指标挑选 seed。TOPK_SIZE=0 关闭候选权重，不影响 best.pth；TOPK_DICE_THRESHOLD 为百分制，best 不受阈值限制。保存的 checkpoint 自带完整模型配置、验证分数和预处理阈值，独立测试严格加载，无需 ImageNet 权重。默认恢复 checkpoint 的阈值与 min-max 开关，可显式覆盖，但不得依据测试集调参。保存原始分辨率 0/255 二值 PNG 至 checkpoint 同级 test/时间戳_后缀/predictions，metrics.csv 为逐图 Dice/IoU（0~1），test_summary.json 为宏平均和追溯信息。SAVE_PNG=0 只评价。训练目录 model_pth/ColonDB/秒级时间戳_seedSEED，日志 logs/，PID/退出码由原背景监督器记录。ColonDB 不支持 Synapse 专用 SMOKE_TEST 参数，真实 GPU 冒烟仍需在服务器进行（MAX_EPOCHS=1、单独输出目录，使用实际准备数据或独立合成数据）。

本次本地完成数据集合成样本、二值指标、泄漏/配对拦截、Python 语法、Shell 语法检查，以及模拟训练/测试进程下 Synapse 与 ColonDB 的 2222→3407→2222 队列回执和顺序检查；没有真实数据、CUDA 或 PyTorch 环境，不宣称真实训练测试已验收。
