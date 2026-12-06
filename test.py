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

args = parser.parse_args()

if args.dataset != "Synapse" or args.num_classes != 9 or args.n_class not in (None, 9) or args.img_size != 224 or args.split_name != "test_vol":
    parser.error("Synapse test requires 9 classes, size 224, split test_vol")
args.volume_path = args.root_path
training_config_path = Path(args.output_dir) / 'config.json'
with file_load("training_config_json", training_config_path):
    run_config = json.loads(training_config_path.read_text())
if run_config['args'].get('smoke_test'):
    parser.error('Smoke checkpoints must not be used for formal test')
check_splits(args.list_dir)
if run_config.get('protocol') != 'author18-12_fixed_final_epoch':
    raise RuntimeError('Legacy run protocol differs; do not mix with author18-12')
if run_config['manifest_sha256'] != manifest_hashes(args.list_dir):
    raise RuntimeError('Manifest changed since training')
with file_load("training_model_config", training_config_path):
    config = CfgNode.load_cfg(run_config['model_config_yaml'])
    config.freeze()
if config.DATA.IMG_SIZE != args.img_size or run_config['args']['num_classes'] != args.num_classes:
    raise ValueError('Training/test model config mismatch')


# 学习注释：对官方12例测试病例执行一次固定权重评价，并将每例每器官指标写入CSV。测试时严格加载已训练模型，不更新参数，不依据测试指标重新选择训练权重。
def inference(args, model, test_save_path=None):
    db_test = Synapse_dataset(base_dir=args.volume_path, split=args.split_name, list_dir=args.list_dir)
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=0)
    logging.info("{} test iterations per epoch".format(len(testloader)))
    model.eval()
    metric_list = 0.0
    rows = []
    case_means = []
    case_lines, organ_lines = [], []
    for i_batch, sampled_batch in tqdm(enumerate(testloader)):
        log_batch_files(sampled_batch, "test_vol")
        # h, w = sampled_batch["image"].size()[2:]
        image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]
        if args.dataset == "datasets":
            case_name = split(case_name.split(",")[0])[-1]
        logging.info("CASE_START %d/%d %s shape=%s", i_batch+1, len(db_test), case_name, tuple(image.shape))
        metric_i = test_single_volume(image, label, model, classes=args.num_classes,
                                      patch_size=[args.img_size, args.img_size],
                                      test_save_path=test_save_path, case=case_name, z_spacing=args.z_spacing, save_png=args.save_png, full_metrics=True)
        for k, (dice, hd95, iou, assd) in enumerate(metric_i, 1):
            rows.append((case_name, k, ORGAN_NAMES[k-1], dice, hd95, iou, assd))
            organ_lines.append("CASE_ORGAN %s class=%d organ=%s Dice=%.4f%% HD95=%.4f IoU=%.4f%% ASSD=%.4f" % (case_name,k,ORGAN_NAMES[k-1],dice*100,hd95,iou*100,assd))
        metric_list += np.array(metric_i)
        mean = np.mean(metric_i, axis=0)
        case_means.append((case_name, mean.tolist()))
        case_lines.append("CASE_MEAN %s Dice=%.4f%% HD95=%.4f IoU=%.4f%% ASSD=%.4f" % (case_name, mean[0]*100, mean[1], mean[2]*100, mean[3]))
    with open(Path(args.result_dir) / 'case_metrics.csv', 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['case_id','class_id','organ','dice','hd95_grid_units','iou','assd_grid_units'])
        writer.writerows(rows)
    report = ["========== SYNAPSE TEST METRICS REPORT ==========", "PART 1: PER CASE MEAN", *case_lines, "PART 2: PER CASE PER ORGAN", *organ_lines, "PART 3: PER ORGAN MEAN"]
    metric_list = metric_list / len(db_test)
    for i in range(1, args.num_classes):
        d, h, j, a = metric_list[i-1]
        report.append("ORGAN_MEAN class=%d organ=%s Dice=%.4f%% HD95=%.4f IoU=%.4f%% ASSD=%.4f" % (i, ORGAN_NAMES[i-1], d*100, h, j*100, a))
    performance = np.mean(metric_list, axis=0)[0]
    mean_hd95 = np.mean(metric_list, axis=0)[1]
    report.extend(['PART 4: OVERALL MEAN', 'Testing performance in specified checkpoint: mean_dice : %f mean_hd95 : %f' % (performance, mean_hd95)])
    report.append('mean_iou=%f mean_assd_grid_units=%f' % (np.mean(metric_list, axis=0)[2], np.mean(metric_list, axis=0)[3]))
    mean = np.mean(metric_list, axis=0)
    report.append("TEST_SUMMARY cases=%d organs=%d Dice=%.4f%% HD95=%.4f IoU=%.4f%% ASSD=%.4f" % (len(db_test), args.num_classes-1, mean[0]*100, mean[1], mean[2]*100, mean[3]))
    report.append("Undefined HD95 entries: %d/%d" % (sum(not np.isfinite(row[4]) for row in rows), len(rows)))
    report.append("Undefined ASSD entries: %d/%d" % (sum(not np.isfinite(row[6]) for row in rows), len(rows)))
    report.append("========== END SYNAPSE TEST METRICS REPORT ==========")
    logging.info("\n%s", "\n".join(report))
    clean = lambda values: [float(v) if np.isfinite(v) else None for v in values]
    persist_json(Path(args.result_dir) / "test_summary.json", {
        "metric_policy": "author_swin_unet_empty_v1",
        "metric_names": ["dice", "hd95_grid_units", "iou", "assd_grid_units"],
        "cases": len(db_test), "overall": clean(mean),
        "per_case": {case: clean(values) for case, values in case_means},
        "per_case_organ": [{"case": x[0], "class_id": x[1], "organ": x[2], "metrics": clean(x[3:])} for x in rows],
        "per_organ": {name: clean(metric_list[i]) for i, name in enumerate(ORGAN_NAMES)},
        "undefined_assd_count": sum(not np.isfinite(row[6]) for row in rows),
    })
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
    args.z_spacing = 1  # legacy grid spacing only; no physical metadata inferred
    args.is_pretrain = True

    snapshot = str(resolve_checkpoint(args.output_dir, run_config, args.checkpoint))
    if not Path(snapshot).is_file():
        raise FileNotFoundError(snapshot)
    snapshot_name = Path(snapshot).name
    if Path(snapshot).resolve().parent != Path(args.output_dir).resolve():
        raise ValueError("Checkpoint must be beside its training config.json")

    if args.result_dir is None:
        log_folder = os.path.join(args.output_dir, 'test', datetime.now().strftime('%Y%m%d%H%M%S%f'))
        os.makedirs(log_folder, exist_ok=False)
    else:
        log_folder = str(Path(args.result_dir).expanduser().resolve())
        if Path(snapshot).resolve().parent not in Path(log_folder).resolve().parents:
            raise ValueError("Test result directory must be inside checkpoint parent")
        if not Path(log_folder).is_dir():
            raise FileNotFoundError(log_folder)
        if (Path(log_folder) / 'case_metrics.csv').exists() or (Path(log_folder) / 'predictions').exists():
            raise FileExistsError(log_folder)
    args.result_dir = log_folder
    configure_run_logging(Path(log_folder) / (snapshot_name + ".log"))
    logging.info(str(args))
    logging.info("METRIC_POLICY author_swin_unet_empty_v1; HD95 grid units; ASSD undefined for empty surface")
    if run_config.get("metric_policy") != "author_swin_unet_empty_v1":
        logging.warning("Legacy training metrics used a different empty-mask rule; rerun test before comparing")
    logging.info("Evaluation checkpoint selected: %s", snapshot)
    if args.save_png:
        check_synapse_png()
        logging.info("SYNAPSE_PNG_PREFLIGHT PASS")

    if args.is_savenii or args.save_png:
        args.test_save_dir = os.path.join(log_folder, "predictions")
        test_save_path = args.test_save_dir
        os.makedirs(test_save_path, exist_ok=True)
    else:
        test_save_path = None
    # Capture actual checkpoint and effective settings, not unused test parser defaults.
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
    net = ViT_seg(config, img_size=args.img_size, num_classes=args.num_classes).cuda()
    from run_diagnostics import log_complexity
    log_complexity(net, Path(log_folder))
    with file_load("checkpoint_deserialize", snapshot):
        state = torch.load(snapshot, map_location='cpu')
    with file_load("checkpoint_apply_strict", snapshot):
        msg = net.load_state_dict(state, strict=True)
    del state
    logging.info("CHECKPOINT_LOAD %s", msg)
    with read_only_evaluation(net):
        inference(args, net, test_save_path)

# python train.py --dataset Synapse --cfg $CFG --root_path $DATA_DIR --max_epochs $EPOCH_TIME --output_dir $OUT_DIR --img_size $IMG_SIZE --base_lr $LEARNING_RATE --batch_size $BATCH_SIZE
# python train.py --output_dir './model_out/datasets' --dataset datasets --img_size 224 --batch_size 32 --cfg configs/swin_tiny_patch4_window7_224_lite.yaml --root_path /media/aicvi/11111bdb-a0c7-4342-9791-36af7eb70fc0/NNUNET_OUTPUT/nnunet_preprocessed/Dataset001_mm/nnUNetPlans_2d_split
# python test.py --output_dir ./model_out/datasets --dataset datasets --cfg configs/swin_tiny_patch4_window7_224_lite.yaml --is_saveni --root_path /media/aicvi/11111bdb-a0c7-4342-9791-36af7eb70fc0/NNUNET_OUTPUT/nnunet_preprocessed/Dataset001_mm/test --max_epoch 150 --base_lr 0.05 --img_size 224 --batch_size 24
