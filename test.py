from os.path import split
from pathlib import Path
from datetime import datetime
from project_paths import SYNAPSE_ROOT, SYNAPSE_LIST, ORGAN_NAMES, manifest_hashes, check_splits, DEFAULT_CFG
import argparse
from checkpoint_policy import resolve_checkpoint
import csv
import json
from yacs.config import CfgNode
import logging
import os
import random
import sys

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import get_config
from datasets.dataset_synapse import Synapse_dataset
from networks.vision_transformer import SwinUnet as ViT_seg
from utils import test_single_volume, check_synapse_png
from evaluation_guard import read_only_evaluation
from run_metadata import environment_snapshot, persist_json, configure_run_logging
from project_paths import sha256_file
from file_load_audit import file_load, log_batch_files, load_ok

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default=str(SYNAPSE_ROOT / 'test_vol_h5'),
                    help='root dir for validation volume data')  # for acdc volume_path=root_dir
parser.add_argument('--dataset', type=str,
                    default='Synapse', help='experiment_name')
parser.add_argument('--num_classes', type=int,
                    default=9, help='output channel of network')
parser.add_argument('--list_dir', type=str,
                    default=str(SYNAPSE_LIST), help='list dir')
parser.add_argument('--output_dir', type=str, required=True, help='exact training run directory')
parser.add_argument('--result_dir', type=str, default=None, help='unique test directory reserved by launcher')
parser.add_argument('--checkpoint', type=str, default=None, help='explicit checkpoint; default last.pth (legacy runs: final epoch file)')
parser.add_argument('--max_iterations', type=int, default=30000, help='maximum epoch number to train')
parser.add_argument('--max_epochs', type=int, default=150, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=24,
                    help='batch_size per gpu')
parser.add_argument('--img_size', type=int, default=224, help='input patch size of network input')
parser.add_argument("--save_prediction", "--is_savenii", dest="is_savenii", action="store_true", help="save lossless NPZ arrays")
parser.add_argument("--save_png", action="store_true", help="render PNG using the reference EMCAD overlay function")
parser.add_argument('--test_save_dir', type=str, default='../predictions', help='saving prediction as nii!')
parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float, default=0.01, help='segmentation network learning rate')
parser.add_argument('--seed', type=int, default=1234, help='random seed')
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
parser.add_argument('--resume', help='resume from checkpoint')
parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
parser.add_argument('--use-checkpoint', action='store_true',
                    help="whether to use gradient checkpointing to save memory")
parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                    help='mixed precision opt level, if O0, no amp is used')
parser.add_argument('--tag', help='tag of experiment')
parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
parser.add_argument('--throughput', action='store_true', help='Test throughput only')

parser.add_argument("--n_class", default=None, type=int)
parser.add_argument("--split_name", default="test_vol", help="Directory of the input list")

# 解析独立测试参数。模型结构实际优先由权重同级训练 config.json 恢复，不能仅凭当前代码默认值猜测。
args = parser.parse_args()

# 限定官方 Synapse 9类、224尺寸和 test_vol，阻止误将其他数据集或训练切片作为正式测试。
if args.dataset != "Synapse" or args.num_classes != 9 or args.n_class not in (None, 9) or args.img_size != 224 or args.split_name != "test_vol":
    parser.error("Synapse test requires 9 classes, size 224, split test_vol")
args.volume_path = args.root_path
# 找到训练目录内的 config.json，作为模型配置、数据划分和实验版本的依据。
training_config_path = Path(args.output_dir) / 'config.json'
with file_load("training_config_json", training_config_path):
    # 读取已持久化的训练配置。
    run_config = json.loads(training_config_path.read_text())
# 拒绝冒烟 checkpoint，因为它只经过少量训练 batch，不能用于正式科研结果。
if run_config['args'].get('smoke_test'):
    parser.error('Smoke checkpoints must not be used for formal test')
# 核对官方划分清单。
check_splits(args.list_dir)
if run_config.get('protocol') != 'author18-12_fixed_final_epoch':
    raise RuntimeError('Legacy run protocol differs; do not mix with author18-12')
# 比较划分清单 SHA256，确保测试使用的病例集合与训练记录一致。
if run_config['manifest_sha256'] != manifest_hashes(args.list_dir):
    raise RuntimeError('Manifest changed since training')
# 从训练配置中恢复真正生效的模型 YAML，而不是直接采用当前仓库默认 YAML。
with file_load("training_model_config", training_config_path):
    config = CfgNode.load_cfg(run_config['model_config_yaml'])
    # freeze 防止后续代码意外覆盖已恢复的结构配置。
    config.freeze()
# 校验模型输入和类别数与训练一致，避免错误的严格权重加载或结果混淆。
if config.DATA.IMG_SIZE != args.img_size or run_config['args']['num_classes'] != args.num_classes:
    raise ValueError('Training/test model config mismatch')


# 对官方12例测试病例执行一次固定权重评价，并将每例每器官指标写入CSV。测试时严格加载已训练模型，不更新参数，不依据测试指标重新选择训练权重。
# 独立测试入口按12个完整3D病例计算8个前景器官的 Dice、HD95、IoU、ASSD。网络本身仍逐张2D切片推理，恢复原始分辨率后堆叠为3D预测，病例级指标在三维体数据上计算。测试完成后集中输出病例平均、病例×器官、
# 器官平均、总体平均，并写 CSV 和 JSON。注意当前总体聚合保留原有 np.mean 口径，未定义距离可能传播为NaN；JSON 中转成 null。
def inference(args, model, test_save_path=None):
    from confusion_counts import sum_counts, format_counts, count_dict
    from research_diagnostics import Report
    research=Report(args.result_dir,'Synapse',['background']+list(ORGAN_NAMES))
    # 使用完整病例数据集与 test_vol 清单，不进行随机训练增强。
    db_test = Synapse_dataset(base_dir=args.volume_path, split=args.split_name, list_dir=args.list_dir)
    # 每次仅加载一个病例且 num_workers=0，避免多个完整3D体积预取造成共享内存或 RAM 压力。
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=0)
    logging.info("{} test iterations per epoch".format(len(testloader)))
    # 切换 eval 模式，关闭训练态随机层。
    model.eval()
    # 初始化跨病例指标累计值，首次相加后变成[8,4]矩阵。
    metric_list = 0.0
    # 保存每个病例每个器官的详细指标，供 CSV 和 JSON 持久化。
    rows = []
    # 保存12病例的器官宏平均结果。
    case_means = []
    # 分开收集病例与器官日志字符串，直到所有病例完成才集中打印，避免与耗时诊断交错。
    case_lines, organ_lines = [], []
    # 按清单顺序逐病例处理，tqdm 显示总体进度。
    for i_batch, sampled_batch in tqdm(enumerate(testloader)):
        log_batch_files(sampled_batch, "test_vol")
        # h, w = sampled_batch["image"].size()[2:]
        # 提取图像、真值和病例编号，形状通常 [1,D,H,W]。
        image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]
        if args.dataset == "datasets":
            case_name = split(case_name.split(",")[0])[-1]
        # 打印病例开始及实际张量尺寸，帮助判断当前运行进度。
        logging.info("CASE_START %d/%d %s shape=%s", i_batch+1, len(db_test), case_name, tuple(image.shape))
        # 调用通用体积推理，full_metrics=True 返回每个前景器官4项指标；可同时导出 NPZ/PNG。
        confusion = []
        metric_i = test_single_volume(image, label, model, classes=args.num_classes,
                                      patch_size=[args.img_size, args.img_size],
                                      test_save_path=test_save_path, case=case_name, z_spacing=args.z_spacing, save_png=args.save_png, full_metrics=True, confusion_out=confusion, research_report=research)
        # 从标签1开始枚举每个器官的四指标元组，名称取 ORGAN_NAMES[k-1]。
        for k, (dice, hd95, iou, assd) in enumerate(metric_i, 1):
            # 保存原始精度的指标及器官名称，背景不参与。
            rows.append((case_name, k, ORGAN_NAMES[k-1], dice, hd95, iou, assd, *confusion[k-1]))
            # 将该器官记录格式化为人可读的百分制 Dice/IoU 和距离指标字符串，稍后集中输出。
            organ_lines.append("CASE_ORGAN %s class=%d organ=%s Dice=%.4f%% HD95=%.4f IoU=%.4f%% ASSD=%.4f" % (case_name,k,ORGAN_NAMES[k-1],dice*100,hd95,iou*100,assd) + ' ' + format_counts(confusion[k-1]))
        # 累加每个器官的跨病例指标。
        metric_list += np.array(metric_i)
        # 沿器官轴平均得到当前病例四项总体指标，不是按器官体积加权。
        mean = np.mean(metric_i, axis=0)
        # 将病例总体值保存到结构化集合。
        case_means.append((case_name, mean.tolist()))
        case_lines.append("CASE_MEAN %s Dice=%.4f%% HD95=%.4f IoU=%.4f%% ASSD=%.4f" % (case_name, mean[0]*100, mean[1], mean[2]*100, mean[3]) + ' ' + format_counts(sum_counts(confusion)))
    # 写入病例×器官 CSV，12×8=96组，便于后续绘图与统计。
    with open(Path(args.result_dir) / 'case_metrics.csv', 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['case_id','class_id','organ','dice','hd95_grid_units','iou','assd_grid_units','TP','TN','FP','FN'])
        writer.writerows(rows)
    # 构建连续报告开头，先病例总体，再病例×器官，再器官平均。
    report = ["========== SYNAPSE TEST METRICS REPORT ==========", "PART 1: PER CASE MEAN", *case_lines, "PART 2: PER CASE PER ORGAN", *organ_lines, "PART 3: PER ORGAN MEAN"]
    # 将累加矩阵除以病例数，得到各器官跨病例宏平均。
    metric_list = metric_list / len(db_test)
    for i in range(1, args.num_classes):
        # 取当前器官的 Dice、HD95、IoU、ASSD。
        d, h, j, a = metric_list[i-1]
        report.append("ORGAN_MEAN class=%d organ=%s Dice=%.4f%% HD95=%.4f IoU=%.4f%% ASSD=%.4f" % (i, ORGAN_NAMES[i-1], d*100, h, j*100, a) + ' ' + format_counts(sum_counts([row[-4:] for row in rows if row[1] == i])))
    # 对8个前景器官的跨病例均值再取平均，得到总体 Dice。
    performance = np.mean(metric_list, axis=0)[0]
    # 以同样方式取得总体 HD95。
    mean_hd95 = np.mean(metric_list, axis=0)[1]
    report.extend(['PART 4: OVERALL MEAN', 'Testing performance in specified checkpoint: mean_dice : %f mean_hd95 : %f' % (performance, mean_hd95)])
    report.append('mean_iou=%f mean_assd_grid_units=%f' % (np.mean(metric_list, axis=0)[2], np.mean(metric_list, axis=0)[3]))
    mean = np.mean(metric_list, axis=0)
    # 在报告中记录病例数量、器官数量与总体四项指标。
    report.append("TEST_SUMMARY cases=%d organs=%d Dice=%.4f%% HD95=%.4f IoU=%.4f%% ASSD=%.4f" % (len(db_test), args.num_classes-1, mean[0]*100, mean[1], mean[2]*100, mean[3]) + ' ' + format_counts(sum_counts([row[-4:] for row in rows])))
    # 记录 HD95 的非有限值数量，方便检查空表面等情况。
    report.append("Undefined HD95 entries: %d/%d" % (sum(not np.isfinite(row[4]) for row in rows), len(rows)))
    # 记录 ASSD 未定义数量；不把 NaN 强行变成0。
    report.append("Undefined ASSD entries: %d/%d" % (sum(not np.isfinite(row[6]) for row in rows), len(rows)))
    report.append("========== END SYNAPSE TEST METRICS REPORT ==========")
    # 将所有报告行拼接成一次 logging.info 输出，避免其他日志插入明细之间。
    logging.info("\n%s", "\n".join(report))
    # 严格 JSON 不接受 NaN/Inf，故将非有限值转换成 None/null，正常值保持原精度。
    clean = lambda values: [float(v) if np.isfinite(v) else None for v in values]
    # 保存总体、病例级、器官级及每病例每器官数据；已有预测无需重新运行即可阅读数值。
    persist_json(Path(args.result_dir) / "test_summary.json", {
        "metric_policy": "author_swin_unet_empty_v1",
        "metric_names": ["dice", "hd95_grid_units", "iou", "assd_grid_units"],
        "cases": len(db_test), "overall": clean(mean),
        "per_case": {case: clean(values) for case, values in case_means},
        "per_case_organ": [{"case": x[0], "class_id": x[1], "organ": x[2], "metrics": clean(x[3:7]), "confusion": count_dict(x[7:])} for x in rows],
        "per_organ": {name: clean(metric_list[i]) for i, name in enumerate(ORGAN_NAMES)},
        "overall_confusion": count_dict(sum_counts([row[-4:] for row in rows])),
        "per_organ_confusion": {name: count_dict(sum_counts([row[-4:] for row in rows if row[2] == name])) for name in ORGAN_NAMES},
        "per_case_confusion": {case: count_dict(sum_counts([row[-4:] for row in rows if row[0] == case])) for case, _ in case_means},
        "undefined_assd_count": sum(not np.isfinite(row[6]) for row in rows),
    })
    research.finish()
    return "Testing Finished!"


if __name__ == "__main__":
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    dataset_name = args.dataset
    # 当前 z_spacing=1 是网格距离口径，不代表真实CT层厚1mm；未读取物理体素间距。
    args.z_spacing = 1  # legacy grid spacing only; no physical metadata inferred
    args.is_pretrain = True

    # 解析显式 checkpoint 或训练目录的最后轮索引，兼容动态 Last 文件名。
    snapshot = str(resolve_checkpoint(args.output_dir, run_config, args.checkpoint))
    if not Path(snapshot).is_file():
        raise FileNotFoundError(snapshot)
    snapshot_name = Path(snapshot).name
    # 要求权重与训练 config.json 位于同一目录，避免配置与权重错配。
    if Path(snapshot).resolve().parent != Path(args.output_dir).resolve():
        raise ValueError("Checkpoint must be beside its training config.json")

    # 若启动器未指定结果目录则按时间戳创建独立测试子目录。
    if args.result_dir is None:
        log_folder = os.path.join(args.output_dir, 'test', datetime.now().strftime('%Y%m%d%H%M%S%f'))
        os.makedirs(log_folder, exist_ok=False)
    else:
        log_folder = str(Path(args.result_dir).expanduser().resolve())
        if Path(snapshot).resolve().parent not in Path(log_folder).resolve().parents:
            raise ValueError("Test result directory must be inside checkpoint parent")
        if not Path(log_folder).is_dir():
            raise FileNotFoundError(log_folder)
        # 若目录已经有指标或预测输出则拒绝覆盖，保护历史测试结果。
        if (Path(log_folder) / 'case_metrics.csv').exists() or (Path(log_folder) / 'predictions').exists():
            raise FileExistsError(log_folder)
    args.result_dir = log_folder
    # 初始化测试日志，文件名对应本次实际权重。
    configure_run_logging(Path(log_folder) / (snapshot_name + ".log"))
    logging.info(str(args))
    # 明确记录空掩膜与距离单位口径，便于不同模型对比。
    logging.info("METRIC_POLICY author_swin_unet_empty_v1; HD95 grid units; ASSD undefined for empty surface")
    if run_config.get("metric_policy") != "author_swin_unet_empty_v1":
        logging.warning("Legacy training metrics used a different empty-mask rule; rerun test before comparing")
    logging.info("Evaluation checkpoint selected: %s", snapshot)
    # 只有开启 PNG 才执行真实渲染预检，提前发现依赖故障。
    if args.save_png:
        check_synapse_png()
        logging.info("SYNAPSE_PNG_PREFLIGHT PASS")

    # 需要保存预测或 PNG 时才创建预测目录；指标 CSV/JSON 不依赖图像保存开关。
    if args.is_savenii or args.save_png:
        args.test_save_dir = os.path.join(log_folder, "predictions")
        test_save_path = args.test_save_dir
        os.makedirs(test_save_path, exist_ok=True)
    else:
        test_save_path = None
    # Capture actual checkpoint and effective settings, not unused test parser defaults.
    # 保存测试实际配置、训练配置、权重校验值、数据清单及运行环境，方便追溯每次测试。
    persist_json(Path(log_folder) / "test_config.json", {
        "args": vars(args),
        "training_config_path": str((Path(args.output_dir) / "config.json").resolve()),
        "training_config_sha256": sha256_file(Path(args.output_dir) / "config.json"),
        "training_args": run_config["args"],
        "training_git": run_config.get("runtime_environment", {}).get("git"),
        "model_config_yaml": config.dump(),
        "checkpoint": snapshot, "checkpoint_sha256": sha256_file(snapshot),
        "checkpoint_size_bytes": Path(snapshot).stat().st_size,
        "checkpoint_selection": "explicit" if args.checkpoint else "fixed_final_epoch",
        "manifest_sha256": manifest_hashes(args.list_dir),
        "effective_test": {"batch_size": 1, "num_workers": 0, "split": "test_vol",
                           "metrics": ["dice", "hd95", "iou", "assd"],
                           "distance_unit": "grid_units", "metric_policy": "author_swin_unet_empty_v1", "gradient_updates": False,
                           "save_predictions": test_save_path is not None, "save_png": args.save_png},
        "runtime_environment": environment_snapshot(torch),
    })
    # 按训练记录恢复结构并在 CUDA 创建网络；不需要重复训练或加载 ImageNet 初始化。
    net = ViT_seg(config, img_size=args.img_size, num_classes=args.num_classes).cuda()
    from run_diagnostics import log_complexity
    # 记录复杂度和参数量，与训练权重严格加载相互独立。
    log_complexity(net, Path(log_folder))
    with file_load("checkpoint_deserialize", snapshot):
        # 将权重先反序列化到CPU，避免在GPU中同时保留整份 checkpoint 和已创建网络。
        state = torch.load(snapshot, map_location='cpu')
    with file_load("checkpoint_apply_strict", snapshot):
        # strict=True 强制匹配所有键及形状；不允许静默跳过不匹配参数。
        msg = net.load_state_dict(state, strict=True)
    # 释放临时 CPU 权重字典，模型中已复制的参数仍保留。
    del state
    logging.info("CHECKPOINT_LOAD %s", msg)
    # 进入只读评价保护，禁止梯度并校验参数/buffer 不变。
    with read_only_evaluation(net):
        # 运行完整病例测试和结果持久化，不调用优化器。
        inference(args, net, test_save_path)

# python train.py --dataset Synapse --cfg $CFG --root_path $DATA_DIR --max_epochs $EPOCH_TIME --output_dir $OUT_DIR --img_size $IMG_SIZE --base_lr $LEARNING_RATE --batch_size $BATCH_SIZE
# python train.py --output_dir './model_out/datasets' --dataset datasets --img_size 224 --batch_size 32 --cfg configs/swin_tiny_patch4_window7_224_lite.yaml --root_path /media/aicvi/11111bdb-a0c7-4342-9791-36af7eb70fc0/NNUNET_OUTPUT/nnunet_preprocessed/Dataset001_mm/nnUNetPlans_2d_split
# python test.py --output_dir ./model_out/datasets --dataset datasets --cfg configs/swin_tiny_patch4_window7_224_lite.yaml --is_saveni --root_path /media/aicvi/11111bdb-a0c7-4342-9791-36af7eb70fc0/NNUNET_OUTPUT/nnunet_preprocessed/Dataset001_mm/test --max_epoch 150 --base_lr 0.05 --img_size 224 --batch_size 24
