import argparse
import os
import random
import json
from pathlib import Path
from project_paths import PROJECT_ROOT, SYNAPSE_ROOT, SYNAPSE_LIST, check_splits, reserve_run_dir, manifest_hashes, sha256_file, effective_base_lr, DEFAULT_CFG
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from networks.vision_transformer import SwinUnet as ViT_seg
from trainer import trainer_synapse
from config import get_config
from synapse_topk import validate_topk_config
from run_metadata import environment_snapshot, persist_json, configure_run_logging
from file_load_audit import file_load

# 命令行参数是训练入口的实际配置来源；部分原作者 YAML 字段来自分类项目，不一定参与训练。执行前检查数据集类别数与输入尺寸，合并网络配置并保存运行快照。
# ArgumentParser 是 Python 命令行参数解析器，Shell 通过 --参数名 值 把环境变量转换为这里的 args 属性。default 只在调用者没有显式传入时生效；type 做字符串到数字等类型的转
# 换；choices 限制合法值。不要把 argparse 默认值与论文默认值混为一谈，实际执行值应检查 Shell、配置文件、后续覆盖以及 config.json。
parser = argparse.ArgumentParser()
# 训练切片目录，默认是公共 Synapse/train_npz；这个路径不是完整三维测试目录。
parser.add_argument('--root_path', type=str,
                    default=str(SYNAPSE_ROOT / 'train_npz'), help='root dir for data')
# 保存完整病例 H5 的路径，用于每轮在线 Dice 及候选权重完整评估，不参与训练梯度。
parser.add_argument('--volume_path', default=str(SYNAPSE_ROOT / 'test_vol_h5'))
# 控制每个 epoch 后是否在12个病例上做只读在线观察；关闭并不禁止最终 Last 命名所需的完整评估。
parser.add_argument('--synapse_online_eval_enabled', type=int, choices=[0,1], default=1)
# 控制在线观察的 Top-N 保存机制；关闭 Top-N 时在线观察器按历史最高 Dice 保存 Best。
parser.add_argument('--synapse_topk_enabled', type=int, choices=[0,1], default=1)
# 榜单允许保留的最多权重数量，不是 batch size，也不是网络头数。
parser.add_argument('--synapse_topk_size', type=int, default=6)
# 入榜门槛为百分制 Dice，例如75而不是0.75；只控制权重保存，不改变损失函数。
parser.add_argument('--synapse_topk_dice_threshold', type=float, default=0.0)
parser.add_argument('--dataset', type=str,
                    default='Synapse', help='experiment_name')
# 划分列表目录含 train.txt 和 test_vol.txt，决定实际使用的数据样本；不按文件夹顺序随机重新划分。
parser.add_argument('--list_dir', type=str,
                    default=str(SYNAPSE_LIST), help='list dir')
# 网络输出通道数等于类别数，Synapse 为9，包括背景0和8个前景器官。
parser.add_argument('--num_classes', type=int,
                    default=9, help='output channel of network')
# 实验输出根目录，后续按超参数与随机种子建立具体运行目录。
parser.add_argument('--output_dir', type=str, default=str(PROJECT_ROOT / 'model_pth'), help='output root')
# 启动器已提前预留的唯一运行目录，避免多个进程覆盖同一结果。
parser.add_argument('--run_dir', type=str, default=None, help='unique directory reserved by launcher')
# 保留作者历史参数；trainer 实际总迭代数按 max_epochs × 每轮 batch 数计算，不能把此默认30000当作实际停止步数。
parser.add_argument('--max_iterations', type=int,
                    default=30000, help='maximum epoch number to train')
# 是否保存最终轮权重，1时只在训练正常结束后保存一次；新版文件名带总体及器官指标，last.json 记录真实名称。
parser.add_argument("--save_last", type=int, choices=[0, 1], default=1,
                    help="save last.pth exactly once after all epochs complete")
# 训练 epoch 数，即完整遍历训练切片的次数。正式默认150，smoke 模式会改为1。
parser.add_argument('--max_epochs', type=int,
                    default=150, help='maximum epoch number to train')
# 每张 GPU 的 batch size；Synapse 224×224 训练切片一次前向的样本数量。当前入口限制单GPU。
parser.add_argument('--batch_size', type=int,
                    default=24, help='batch_size per gpu')
# GPU 数目参数保留，但下方校验只允许1；物理 GPU 选择由 CUDA_VISIBLE_DEVICES 控制。
parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
# 确定性模式影响 cuDNN 算法选择，并不保证不同 GPU、PyTorch 版本之间逐位相同。
parser.add_argument('--deterministic', type=int, default=1,
                    help='whether use deterministic training')
# 初始学习率输入值；若 batch 满足作者的缩放条件，后续会自动乘 batch/24。
parser.add_argument('--base_lr', type=float, default=0.05,
                    help='segmentation network learning rate')
# 训练输入的边长，当前经过验证的配置限定224；不仅影响数据缩放，也与各级窗口网格、位置偏置及预训练匹配相关。
parser.add_argument('--img_size', type=int,
                    default=224, help='input patch size of network input')
# 随机种子影响 Python、NumPy、PyTorch 初始化、数据顺序和增强；不同种子分别创建实验。
parser.add_argument('--seed', type=int,
                    default=1234, help='random seed')
# YAML 路径，合并基础配置及命令行 --opts 后得到实际网络配置。
parser.add_argument('--cfg', type=str, default=str(DEFAULT_CFG), metavar="FILE", help='path to config file', )
parser.add_argument(
    "--opts",
    help="Modify config options by adding 'KEY VALUE' pairs. ",
    default=None,
    nargs='+',
)
parser.add_argument('--zip', action='store_true', help='use zipped dataset instead of folder dataset')
parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                    help='no: no cache, '
                         'full: cache all data, '
                         'part: sharding the dataset into nonoverlapping pieces and only cache one piece')
# 保留配置入口中的 resume 参数；不能仅凭参数存在就认定训练器实现完整断点恢复。
parser.add_argument('--resume', help='resume from checkpoint')
# 保留梯度累积配置参数；当前 trainer 每个 batch 调用 optimizer.step，并没有实现累积步数的训练逻辑。
parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
# 梯度检查点通过模型配置传入 Swin block，与磁盘权重保存不是同一概念。
parser.add_argument('--use-checkpoint', action='store_true',
                    help="whether to use gradient checkpointing to save memory")
# 保留 AMP 配置入口，但 trainer 实际未使用 autocast 或 GradScaler；training_runtime.json 的 amp_used=False 才反映此实现。
parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                    help='mixed precision opt level, if O0, no amp is used')
parser.add_argument('--tag', help='tag of experiment')
parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
parser.add_argument('--throughput', action='store_true', help='Test throughput only')
# parser.add_argument("--dataset_name", default="datasets")
parser.add_argument("--n_class", default=None, type=int, help="legacy alias; Synapse requires 9")
# DataLoader 工作进程数量，影响读取速度与 CPU/RAM/共享内存压力，不改变模型拓扑。
parser.add_argument("--num_workers", default=8, type=int)
parser.add_argument("--eval_interval", default=1, type=int)
# 快速冒烟测试只跑少量 batch 并验证梯度、参数更新及严格权重重载；不能将其结果用于正式论文比较。
parser.add_argument("--smoke_test", action="store_true", help="two train batches, final checkpoint reload in isolated directory")

# 解析命令行并建立 args；后续代码会对部分参数做校验和调整。
args = parser.parse_args()
# 先复制原始请求参数，便于对比实际生效值（例如学习率缩放）。
requested_args = vars(args).copy()
if args.dataset != "Synapse":
    parser.error("Only Synapse is currently adapted")
# 限制9类、224尺寸，避免使用不匹配的网络配置误跑；这是工程校验，并不声称 Swin 理论上只支持224。
if args.num_classes != 9 or args.n_class not in (None, 9) or args.img_size != 224:
    parser.error("Synapse requires 9 classes and the verified configuration size 224")
# 限制 batch、epoch 与评估间隔为正数并限定单GPU；当前 GPU 选择方式不依赖多卡 DataParallel。
if args.batch_size < 1 or args.max_epochs < 1 or args.eval_interval < 1 or args.n_gpu != 1:
    parser.error("Positive batch/epoch/eval interval and single GPU required")
# 校验榜单开关、容量与百分制阈值，尽早暴露配置错误。
validate_topk_config(args.synapse_topk_enabled, args.synapse_topk_size, args.synapse_topk_dice_threshold)
# 冒烟模式关闭在线12病例评估，保证只用于短流程验收。
if args.smoke_test:
    args.synapse_online_eval_enabled = 0
# 读取并合并 YAML、命令行配置，构造后续模型所需的 YACS 对象。
config = get_config(args)

# 主入口保护，只有直接运行 train.py 时执行训练；导入时不会进入此块。
if __name__ == "__main__":
    # 非确定性模式允许 cuDNN 选择较快算法。
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        # 关闭 benchmark 以避免不同输入条件触发动态算法搜索。
        cudnn.benchmark = False
        # 要求使用确定性 cuDNN 算法；并非所有 GPU 运算都因此确定。
        cudnn.deterministic = True

    # 设定 Python random 种子，影响随机旋转、翻转分支等。
    random.seed(args.seed)
    # 设定 NumPy 种子，影响增强角度、旋转次数等。
    np.random.seed(args.seed)
    # 设定 PyTorch CPU 随机数生成器，影响模型初始化及数据抽样。
    torch.manual_seed(args.seed)
    # 设定 CUDA 随机数种子，影响 GPU 上随机操作如 DropPath。
    torch.cuda.manual_seed(args.seed)

    dataset_name = args.dataset
    # 验证原作者18/12划分清单，防止病例集合错误；不新建验证集。
    check_splits(args.list_dir)
    # 训练数据目录必须存在；此处不自动下载缺失数据。
    if not Path(args.root_path).is_dir():
        raise FileNotFoundError(args.root_path)
    # 正式训练还要求完整测试体目录存在，因为候选和最终权重需要病例级评估。
    if not args.smoke_test and not Path(args.volume_path).is_dir():
        raise FileNotFoundError(args.volume_path)
    # 预训练路径审计只验证文件存在，此时尚未证明参数成功映射。
    with file_load("pretrained_deserialize", str(config.MODEL.PRETRAIN_CKPT), report_success=False):
        if not config.MODEL.PRETRAIN_CKPT or not Path(config.MODEL.PRETRAIN_CKPT).is_file():
            raise FileNotFoundError(str(config.MODEL.PRETRAIN_CKPT))

    # 计算实际初始学习率；作者条件为 batch!=24 且能被6整除时乘 batch/24。比如12会把0.05缩放为0.025，不能先手动缩成0.025再传入，否则实际只有0.0125。
    args.base_lr = effective_base_lr(args.base_lr, args.batch_size)
    # 冒烟输出单独隔离并将 epoch 限为1，避免污染正式实验结果。
    if args.smoke_test:
        args.output_dir = str(Path(args.output_dir) / "SMOKE_TEST")
        args.max_epochs = 1
        args.eval_interval = 1
    # 未由启动器预留目录时，Python 自行分配新的独立运行目录。
    if args.run_dir is None:
        args.output_dir = reserve_run_dir(args)
    else:
        reserved = Path(args.run_dir).expanduser().resolve()
        if not reserved.is_dir():
            raise FileNotFoundError(str(reserved))
        args.output_dir = str(reserved)
    # 初始化训练日志文件与控制台输出，记录后续配置和每轮结果。
    configure_run_logging(Path(args.output_dir) / "train.log")
    # 在创建模型之前持久化实验依据。这里同时记录原始请求参数、实际参数、网络 YAML、划分和预训练 SHA256、软件版本以及 Git 环境。未来从权重旁边恢复实验时，要优先查看真实配置，不能只根据文件名猜测训练条件。
    persist_json(Path(args.output_dir) / "config.json", {
        "protocol": "author18-12_fixed_final_epoch",
        "online_test_observation": bool(args.synapse_online_eval_enabled),
        "formal_checkpoint_policy": "fixed_final_epoch" if args.save_last else "final_checkpoint_disabled",
        "save_last": args.save_last,
        "metric_policy": "author_swin_unet_empty_v1",
        "requested_args": requested_args, "args": vars(args),
        "model_config_yaml": config.dump(),
        "manifest_sha256": manifest_hashes(args.list_dir),
        "pretrained_sha256": sha256_file(config.MODEL.PRETRAIN_CKPT),
        "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
        "runtime_environment": environment_snapshot(torch),
    })
    # 构建 SwinUnet 包装模块并迁移至 CUDA。注意这个 ViT_seg 是 import 时设置的别名，不代表 TransUNet；内部真实核心是 SwinTransformerSys。输出9个通道，输入224×2
    # 24。CUDA_VISIBLE_DEVICES 决定逻辑 cuda:0 映射到哪张物理卡。
    net = ViT_seg(config, img_size=args.img_size, num_classes=args.num_classes).cuda()
    # 加载 ImageNet 预训练并镜像匹配 decoder 参数。预训练是初始化，不是恢复上一轮优化器状态。
    net.load_from(config)
    from run_diagnostics import log_complexity, log_first_forward_stages
    # 记录复杂度与参数量，统计口径与工具有关；不把理论 FLOPs 当作真实推理耗时。
    log_complexity(net, Path(args.output_dir))
    # 安装首次前向阶段的诊断记录，帮助查看张量路径。
    log_first_forward_stages(net)

    # trainer = {'Synapse': trainer_synapse}
    # 将已初始化的网络、运行参数和输出目录交给 trainer_synapse，正式进入优化循环。
    trainer_synapse(args, net, args.output_dir)


# python train.py --output_dir ./model_out/datasets --dataset datasets --img_size 224 --batch_size 32 --cfg configs/swin_tiny_patch4_window7_224_lite.yaml --root_path /media/aicvi/11111bdb-a0c7-4342-9791-36af7eb70fc0/NNUNET_OUTPUT/nnunet_preprocessed/Dataset001_mm/nnUNetPlans_2d_split