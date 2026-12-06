# --------------------------------------------------------
# Swin Transformer
# Copyright (c) 2021 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Written by Ze Liu
# --------------------------------------------------------'

import os
import yaml
from project_paths import DEFAULT_PRETRAINED
from file_load_audit import file_load
from yacs.config import CfgNode as CN

# YACS 的 CfgNode 是可嵌套配置对象，允许通过点号读取属性、从 YAML 合并、从命令行覆盖以及 freeze 锁定。这里建立全局基础模板，实际每次调用 get_config 会 clone 后修改。阅读时必须
# 区分基础配置、YAML 覆盖、命令行覆盖和训练器真正读取的参数：例如 _C.TRAIN.OPTIMIZER.NAME='adamw' 只是遗留分类配置，而当前 Synapse trainer 实际显式构造 SGD；_C.
# MODEL.NUM_CLASSES=1000 也不是最终分割输出9类。不能把此文件中全部默认值直接写成论文实验超参数。
_C = CN()

# Base config files
# BASE 是配置继承列表；空字符串表示没有额外基础文件。后续递归合并时先加载父配置，再加载当前文件。
_C.BASE = ['']

# -----------------------------------------------------------------------------
# Data settings
# -----------------------------------------------------------------------------
# 建立数据配置子节点，其中一部分是原 Swin 分类工程保留字段。
_C.DATA = CN()
# Batch size for a single GPU, could be overwritten by command line argument
# 基础 batch 默认128，但 update_config 由 args.batch_size 覆盖；Synapse 启动脚本通常传24。
_C.DATA.BATCH_SIZE = 128
# Path to dataset, could be overwritten by command line argument
# 遗留数据路径字段，实际训练 Dataset 使用 args.root_path 和 args.list_dir。
_C.DATA.DATA_PATH = ''
# Dataset name
# 基础配置名称 imagenet 表示来源于分类配置，不代表当前医学分割训练使用 ImageNet 数据集。
_C.DATA.DATASET = 'imagenet'
# Input image size
# 输入图像边长，模型构造与 PatchEmbed 使用 config.DATA.IMG_SIZE；训练入口限定224。
_C.DATA.IMG_SIZE = 224
# Interpolation to resize image (random, bilinear, bicubic)
# 原分类数据预处理配置，实际医学图像 resize 在 RandomGenerator 中显式指定 scipy.zoom order。
_C.DATA.INTERPOLATION = 'bicubic'
# Use zipped dataset instead of folder dataset
# could be overwritten by command line argument
# ZIP_MODE 为继承的分类数据读取选项，Synapse Dataset 实际读取 NPZ/H5。
_C.DATA.ZIP_MODE = False
# Cache Data in Memory, could be overwritten by command line argument
# 分类数据缓存策略字段，不应与 Synapse DataLoader 的真实缓存行为混淆。
_C.DATA.CACHE_MODE = 'part'
# Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.
# 页锁定内存配置项；当前 trainer 在构造 DataLoader 时明确传入 pin_memory=True。
_C.DATA.PIN_MEMORY = True
# Number of data loading threads
# 基础 workers 默认8，当前训练器实际读取 args.num_workers。
_C.DATA.NUM_WORKERS = 8

# -----------------------------------------------------------------------------
# Model settings
# -----------------------------------------------------------------------------
# 建立模型配置子树，SwinUnet 包装类从此读取具体网络构造参数。
_C.MODEL = CN()
# Model type
# 标识网络类型为 swin；核心实现由 Python 直接构造 SwinTransformerSys。
_C.MODEL.TYPE = 'swin'
# Model name
# 模型名称标识 Swin-Tiny 224、patch4、window7 版本。
_C.MODEL.NAME = 'swin_tiny_patch4_window7_224'
# Checkpoint to resume, could be overwritten by command line argument
# 默认 ImageNet 预训练路径，启动器通常通过 --opts MODEL.PRETRAIN_CKPT 显式覆盖。
_C.MODEL.PRETRAIN_CKPT = str(DEFAULT_PRETRAINED)
# 遗留断点路径；是否真正恢复优化器、调度器与epoch需要检查训练器，不由此字段单独决定。
_C.MODEL.RESUME = ''
# Number of classes, overwritten in data preparation
# 分类基础配置默认1000类；Synapse wrapper 的 num_classes 显式传9，实际输出不是1000。
_C.MODEL.NUM_CLASSES = 1000
# Dropout rate
# 普通 Dropout 概率，作用于 token/MLP/投影等位置，由实际模型构造传入。
_C.MODEL.DROP_RATE = 0.0
# Drop path rate
# 随机深度的最大概率基础值0.1；当前 lite YAML 覆盖为0.2。
_C.MODEL.DROP_PATH_RATE = 0.1
# Label Smoothing
# 分类标签平滑字段；trainer 的 CE 使用 CrossEntropyLoss() 默认构造，没有把此值传入。
_C.MODEL.LABEL_SMOOTHING = 0.1

# Swin Transformer parameters
# Swin 专属结构参数子节点。以下字段与 token 形状、注意力层以及预训练权重匹配关系密切。
_C.MODEL.SWIN = CN()
# PatchEmbed 默认边长4，224输入变成56×56 token 网格。改变该值会改变首层卷积权重形状和后续分辨率。
_C.MODEL.SWIN.PATCH_SIZE = 4
# 核心网络要求3通道，包装层会把单通道CT重复为3通道以适配预训练。
_C.MODEL.SWIN.IN_CHANS = 3
# 最浅 token 宽度96，编码四级依次为96、192、384、768。
_C.MODEL.SWIN.EMBED_DIM = 96
# 基础深度为[2,2,6,2]，当前 lite YAML 实际覆盖为[2,2,2,2]。
_C.MODEL.SWIN.DEPTHS = [2, 2, 6, 2]
# 遗留 decoder depth 配置；本分支实际解码构造使用 depths 的反向索引，wrapper 没有传入该独立字段。
_C.MODEL.SWIN.DECODER_DEPTHS = [2, 2, 6, 2]
# 每个 stage 的注意力头数为3、6、12、24，各级 C/head=32。
_C.MODEL.SWIN.NUM_HEADS = [3, 6, 12, 24]
# 窗口边长7，默认 stage 网格56、28、14、7均能被整除。
_C.MODEL.SWIN.WINDOW_SIZE = 7
# MLP 隐藏层宽度比例4，每个 token 先扩展为4C再压回C。
_C.MODEL.SWIN.MLP_RATIO = 4.
# QKV 投影包含可学习偏置。
_C.MODEL.SWIN.QKV_BIAS = True
# 若不显式指定 scale，则注意力使用每头维度的 -0.5 次幂。
_C.MODEL.SWIN.QK_SCALE = None
# 是否使用额外绝对位置 embedding，默认关闭；相对位置偏置不受此开关控制。
_C.MODEL.SWIN.APE = False
# PatchEmbed 之后是否进行 LayerNorm，默认开启。
_C.MODEL.SWIN.PATCH_NORM = True
# 最终上采样策略的配置标识；包装层未单独传该字段，核心构造默认同样为 expand_first。
_C.MODEL.SWIN.FINAL_UPSAMPLE= "expand_first"

# -----------------------------------------------------------------------------
# Training settings
# -----------------------------------------------------------------------------
# 下列训练配置多来自原分类工程。当前 Synapse trainer 直接使用 args 和显式 SGD/多项式学习率，因此不要把这些遗留默认值当作实际训练超参数。
_C.TRAIN = CN()
# 遗留起始轮次字段；当前训练循环从0开始。
_C.TRAIN.START_EPOCH = 0
# 分类基础 epoch=300；实际 Synapse 轮数为 args.max_epochs 默认150。
_C.TRAIN.EPOCHS = 300
# 分类 warmup 轮数；当前 Synapse 训练器没有调用此 warmup 配置。
_C.TRAIN.WARMUP_EPOCHS = 20
# 分类基础权重衰减0.05；实际 SGD weight_decay=0.0001。
_C.TRAIN.WEIGHT_DECAY = 0.05
# 分类基础学习率5e-4；Synapse 实际使用 args.base_lr，默认请求0.05并可能按batch缩放。
_C.TRAIN.BASE_LR = 5e-4
# 遗留预热学习率；当前 trainer 未执行该预热。
_C.TRAIN.WARMUP_LR = 5e-7
# 遗留最小学习率；当前 polynomial 公式未使用此字段。
_C.TRAIN.MIN_LR = 5e-6
# Clip gradient norm
# 遗留梯度裁剪阈值；当前 trainer 没有调用 clip_grad_norm_。
_C.TRAIN.CLIP_GRAD = 5.0
# Auto resume from latest checkpoint
# 自动恢复配置字段不代表本训练器已经实现自动恢复。
_C.TRAIN.AUTO_RESUME = True
# Gradient accumulation steps
# could be overwritten by command line argument
# 梯度累积配置；当前 trainer 每批直接更新优化器。
_C.TRAIN.ACCUMULATION_STEPS = 0
# Whether to use gradient checkpointing to save memory
# could be overwritten by command line argument
# 梯度检查点开启时会在部分 block 反向中重算激活，减小显存并增加计算；默认关闭。
_C.TRAIN.USE_CHECKPOINT = False

# LR scheduler
# 分类学习率调度配置节点；实际 Synapse 使用 trainer 中明确的 polynomial 公式。
_C.TRAIN.LR_SCHEDULER = CN()
# cosine 是遗留默认，不是当前实验实际学习率策略。
_C.TRAIN.LR_SCHEDULER.NAME = 'cosine'
# Epoch interval to decay LR, used in StepLRScheduler
# 遗留阶梯衰减轮数。
_C.TRAIN.LR_SCHEDULER.DECAY_EPOCHS = 30
# LR decay rate, used in StepLRScheduler
# 遗留阶梯衰减比例。
_C.TRAIN.LR_SCHEDULER.DECAY_RATE = 0.1

# Optimizer
# 分类优化器配置节点，实际 trainer 不使用此处构造 AdamW。
_C.TRAIN.OPTIMIZER = CN()
# AdamW 是基础配置名称，但当前 Synapse 使用 SGD。
_C.TRAIN.OPTIMIZER.NAME = 'adamw'
# Optimizer Epsilon
# 遗留优化器 epsilon，当前 SGD 不读取它。
_C.TRAIN.OPTIMIZER.EPS = 1e-8
# Optimizer Betas
# Adam 类优化器的 beta 参数，当前 SGD 不使用。
_C.TRAIN.OPTIMIZER.BETAS = (0.9, 0.999)
# SGD momentum
# 动量默认0.9与当前实际 SGD 一致，但当前值由 trainer 显式传入。
_C.TRAIN.OPTIMIZER.MOMENTUM = 0.9

# -----------------------------------------------------------------------------
# Augmentation settings
# -----------------------------------------------------------------------------
# 分类数据增强配置。Synapse 当前实际增强逻辑在 datasets/dataset_synapse.py 的 RandomGenerator，使用随机旋转、翻转与 resize，不使用这里的 Mixup/CutMix
# /AutoAugment 参数。
_C.AUG = CN()
# Color jitter factor
# 分类颜色抖动强度，不能据此认定灰度 CT 执行该增强。
_C.AUG.COLOR_JITTER = 0.4
# Use AutoAugment policy. "v0" or "original"
# 遗留自动增强策略，未接入当前 Synapse Dataset。
_C.AUG.AUTO_AUGMENT = 'rand-m9-mstd0.5-inc1'
# Random erase prob
# 分类随机擦除概率，当前医学数据增强未使用。
_C.AUG.REPROB = 0.25
# Random erase mode
_C.AUG.REMODE = 'pixel'
# Random erase count
_C.AUG.RECOUNT = 1
# Mixup alpha, mixup enabled if > 0
# 分类 Mixup 系数，不属于当前实际医学分割增强。
_C.AUG.MIXUP = 0.8
# Cutmix alpha, cutmix enabled if > 0
# 分类 CutMix 系数，当前训练器未调用。
_C.AUG.CUTMIX = 1.0
# Cutmix min/max ratio, overrides alpha and enables cutmix if set
_C.AUG.CUTMIX_MINMAX = None
# Probability of performing mixup or cutmix when either/both is enabled
_C.AUG.MIXUP_PROB = 1.0
# Probability of switching to cutmix when both mixup and cutmix enabled
_C.AUG.MIXUP_SWITCH_PROB = 0.5
# How to apply mixup/cutmix params. Per "batch", "pair", or "elem"
_C.AUG.MIXUP_MODE = 'batch'

# -----------------------------------------------------------------------------
# Testing settings
# -----------------------------------------------------------------------------
# 遗留分类测试配置节点；当前独立医学测试逐切片推理并重建3D病例。
_C.TEST = CN()
# Whether to use center crop when testing
_C.TEST.CROP = True

# -----------------------------------------------------------------------------
# Misc
# -----------------------------------------------------------------------------
# Mixed precision opt level, if O0, no amp is used ('O0', 'O1', 'O2')
# overwritten by command line argument
# AMP 配置标识；实际 trainer 没有 autocast/GradScaler，训练运行记录 amp_used=False。
_C.AMP_OPT_LEVEL = ''
# Path to output folder, overwritten by command line argument
# 分类输出路径字段，当前实验实际目录由 train.py 与 project_paths.py 确定。
_C.OUTPUT = ''
# Tag of experiment, overwritten by command line argument
# 可选实验标记，不改变模型拓扑。
_C.TAG = 'default'
# Frequency to save checkpoint
# 分类保存频率字段；当前权重保存由在线观察、固定轮次及 Last 逻辑控制。
_C.SAVE_FREQ = 1
# Frequency to logging info
# 遗留打印间隔字段；实际 trainer 按 epoch 汇总日志。
_C.PRINT_FREQ = 10
# Fixed random seed
# 分类基础 seed，实际训练由 args.seed 设置四类随机数生成器。
_C.SEED = 0
# Perform evaluation only, overwritten by command line argument
_C.EVAL_MODE = False
# Test throughput only, overwritten by command line argument
_C.THROUGHPUT_MODE = False
# local rank for DistributedDataParallel, given by command line argument
# 遗留分布式 rank 字段，当前正式入口限定单GPU。
_C.LOCAL_RANK = 0


# 递归合并 YAML 配置的函数。YACS 初始可能被冻结，因此先 defrost；若当前 YAML 声明 BASE，则按相对路径先合并父配置，然后当前文件覆盖同名字段。最后 freeze，避免后续不小心修改实际模型参数。
def _update_config_from_file(config, cfg_file):
    # 解除冻结以允许配置写入。
    config.defrost()
    # 记录配置文件读取成功或失败，便于追溯实际来源。
    with file_load("yaml_read", cfg_file):
        with open(cfg_file, 'r') as f:
            # 解析 YAML 为 Python 对象，随后读取 BASE 继承列表。
            yaml_cfg = yaml.load(f, Loader=yaml.FullLoader)

    # 遍历声明的父配置文件。
    for cfg in yaml_cfg.setdefault('BASE', ['']):
        if cfg:
            # 递归加载父配置，父文件路径相对于当前 YAML 目录。
            _update_config_from_file(
                config, os.path.join(os.path.dirname(cfg_file), cfg)
            )
    print('=> merge config from {}'.format(cfg_file))
    # 单独记录 YACS 合并动作，读取成功不等于字段合并合法。
    with file_load("yaml_merge", cfg_file):
        # 将当前 YAML 覆盖到基础配置中；类型和键名需符合 YACS 约束。
        config.merge_from_file(cfg_file)
    # 冻结合并后的配置，保护其值不被随意修改。
    config.freeze()


# 更新优先级：基础模板→YAML 继承与当前文件→命令行 --opts→显式 args 字段。最后 freeze。网络包装层读取最终配置，训练器部分超参数则直接读取 args。注意不是所有配置字段都会被实际代码访问。
def update_config(config, args):
    # 先读取指定 YAML 文件。
    _update_config_from_file(config, args.cfg)

    # 临时解除冻结以便进行命令行覆盖。
    config.defrost()
    # 若用户提供 --opts，则合并对应配置键值列表。
    if args.opts:
        # 例如 MODEL.PRETRAIN_CKPT 路径覆盖默认预训练位置。
        config.merge_from_list(args.opts)

    # 将命令行实际 img_size 写入网络输入配置，保证 PatchEmbed 与数据预处理使用同一尺寸。
    config.DATA.IMG_SIZE = args.img_size
    # merge from specific arguments
    # batch_size 非零时写入配置；实际训练器还直接读取 args.batch_size。
    if args.batch_size:
        config.DATA.BATCH_SIZE = args.batch_size
    if args.zip:
        config.DATA.ZIP_MODE = True
    if args.cache_mode:
        config.DATA.CACHE_MODE = args.cache_mode
    # 若提供 resume 参数则写入配置，但不会因此自动实现完整训练断点恢复。
    if args.resume:
        config.MODEL.RESUME = args.resume
    if args.accumulation_steps:
        config.TRAIN.ACCUMULATION_STEPS = args.accumulation_steps
    # 用户要求梯度检查点时打开模型配置，后续 Swin block 会据此选择重算路径。
    if args.use_checkpoint:
        config.TRAIN.USE_CHECKPOINT = True
    # 将 AMP 标识写入配置；实际是否使用混合精度必须看 trainer。
    if args.amp_opt_level:
        config.AMP_OPT_LEVEL = args.amp_opt_level
    if args.tag:
        config.TAG = args.tag
    if args.eval:
        config.EVAL_MODE = True
    if args.throughput:
        config.THROUGHPUT_MODE = True

    # 锁定最终配置，防止模型构造后被意外修改。
    config.freeze()


# 返回本次运行专属的最终 YACS 配置。
def get_config(args):
    """Get a yacs CfgNode object with default values."""
    # Return a clone so that the defaults will not be altered
    # This is for the "local variable" use pattern
    # 克隆全局基础模板，不直接修改共享全局对象。
    config = _C.clone()
    # 依次合并本次运行的 YAML 和命令行参数。
    update_config(config, args)

    # 返回已冻结配置，供 SwinUnet 构造及实验记录。
    return config
