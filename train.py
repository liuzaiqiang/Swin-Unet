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

# 学习注释：命令行参数是训练入口的实际配置来源；部分原作者 YAML 字段来自分类项目，不一定参与训练。执行前检查数据集类别数与输入尺寸，合并网络配置并保存运行快照。
parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default=str(SYNAPSE_ROOT / 'train_npz'), help='root dir for data')
parser.add_argument('--volume_path', default=str(SYNAPSE_ROOT / 'test_vol_h5'))
parser.add_argument('--synapse_online_eval_enabled', type=int, choices=[0,1], default=1)
parser.add_argument('--synapse_topk_enabled', type=int, choices=[0,1], default=1)
parser.add_argument('--synapse_topk_size', type=int, default=6)
parser.add_argument('--synapse_topk_dice_threshold', type=float, default=0.0)
parser.add_argument('--dataset', type=str,
                    default='Synapse', help='experiment_name')
parser.add_argument('--list_dir', type=str,
                    default=str(SYNAPSE_LIST), help='list dir')
parser.add_argument('--num_classes', type=int,
                    default=9, help='output channel of network')
parser.add_argument('--output_dir', type=str, default=str(PROJECT_ROOT / 'model_pth'), help='output root')
parser.add_argument('--run_dir', type=str, default=None, help='unique directory reserved by launcher')
parser.add_argument('--max_iterations', type=int,
                    default=30000, help='maximum epoch number to train')
parser.add_argument("--save_last", type=int, choices=[0, 1], default=1,
                    help="save last.pth exactly once after all epochs complete")
parser.add_argument('--max_epochs', type=int,
                    default=150, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int,
                    default=24, help='batch_size per gpu')
parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
parser.add_argument('--deterministic', type=int, default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float, default=0.05,
                    help='segmentation network learning rate')
parser.add_argument('--img_size', type=int,
                    default=224, help='input patch size of network input')
parser.add_argument('--seed', type=int,
                    default=1234, help='random seed')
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
# parser.add_argument("--dataset_name", default="datasets")
parser.add_argument("--n_class", default=None, type=int, help="legacy alias; Synapse requires 9")
parser.add_argument("--num_workers", default=8, type=int)
parser.add_argument("--eval_interval", default=1, type=int)
parser.add_argument("--smoke_test", action="store_true", help="two train batches, final checkpoint reload in isolated directory")

args = parser.parse_args()
requested_args = vars(args).copy()
if args.dataset != "Synapse":
    parser.error("Only Synapse is currently adapted")
if args.num_classes != 9 or args.n_class not in (None, 9) or args.img_size != 224:
    parser.error("Synapse requires 9 classes and the verified configuration size 224")
if args.batch_size < 1 or args.max_epochs < 1 or args.eval_interval < 1 or args.n_gpu != 1:
    parser.error("Positive batch/epoch/eval interval and single GPU required")
validate_topk_config(args.synapse_topk_enabled, args.synapse_topk_size, args.synapse_topk_dice_threshold)
if args.smoke_test:
    args.synapse_online_eval_enabled = 0
config = get_config(args)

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
    check_splits(args.list_dir)
    if not Path(args.root_path).is_dir():
        raise FileNotFoundError(args.root_path)
    if args.synapse_online_eval_enabled and not Path(args.volume_path).is_dir():
        raise FileNotFoundError(args.volume_path)
    with file_load("pretrained_deserialize", str(config.MODEL.PRETRAIN_CKPT), report_success=False):
        if not config.MODEL.PRETRAIN_CKPT or not Path(config.MODEL.PRETRAIN_CKPT).is_file():
            raise FileNotFoundError(str(config.MODEL.PRETRAIN_CKPT))

    args.base_lr = effective_base_lr(args.base_lr, args.batch_size)
    if args.smoke_test:
        args.output_dir = str(Path(args.output_dir) / "SMOKE_TEST")
        args.max_epochs = 1
        args.eval_interval = 1
    if args.run_dir is None:
        args.output_dir = reserve_run_dir(args)
    else:
        reserved = Path(args.run_dir).expanduser().resolve()
        if not reserved.is_dir():
            raise FileNotFoundError(str(reserved))
        args.output_dir = str(reserved)
    configure_run_logging(Path(args.output_dir) / "train.log")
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
    net = ViT_seg(config, img_size=args.img_size, num_classes=args.num_classes).cuda()
    net.load_from(config)
    from run_diagnostics import log_complexity, log_first_forward_stages
    log_complexity(net, Path(args.output_dir))
    log_first_forward_stages(net)

    # trainer = {'Synapse': trainer_synapse}
    trainer_synapse(args, net, args.output_dir)


# python train.py --output_dir ./model_out/datasets --dataset datasets --img_size 224 --batch_size 32 --cfg configs/swin_tiny_patch4_window7_224_lite.yaml --root_path /media/aicvi/11111bdb-a0c7-4342-9791-36af7eb70fc0/NNUNET_OUTPUT/nnunet_preprocessed/Dataset001_mm/nnUNetPlans_2d_split