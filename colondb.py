"""Swin-Unet binary 2-D adaptation. Train uses only train/val; test is independent."""
import argparse
import csv
import logging
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from yacs.config import CfgNode

from config import get_config
from datasets.dataset_colondb import ColonDBDataset, check_disjoint, binary_scores
from networks.vision_transformer import SwinUnet
from run_metadata import configure_run_logging, environment_snapshot, persist_json
from project_paths import sha256_file
from utils import DiceLoss


def worker_seed(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def loader(ds, args, train=False):
    return DataLoader(ds, batch_size=args.batch_size if train else 1,
                      shuffle=train, num_workers=args.num_workers,
                      pin_memory=args.device.startswith("cuda"), worker_init_fn=worker_seed,
                      generator=torch.Generator().manual_seed(args.seed))


def config_for_train(args):
    args.opts = ["MODEL.PRETRAIN_CKPT", args.pretrained_weight]
    args.zip = args.resume = args.accumulation_steps = args.use_checkpoint = None
    args.cache_mode = args.amp_opt_level = args.tag = args.eval = args.throughput = None
    return get_config(args)


@torch.no_grad()
def evaluate(model, batches, device, threshold, minmax, out=None):
    model.eval()
    rows = []
    if out is not None:
        out.mkdir(exist_ok=False)
    for image, mask, names in batches:
        target = mask[0].numpy().astype(bool)
        logits = model(image.to(device, non_blocking=True))
        # Two-class softmax foreground equals sigmoid(foreground - background).
        margin = logits[:, 1:2] - logits[:, 0:1]
        probability = torch.sigmoid(F.interpolate(margin, target.shape, mode="bilinear",
                                                  align_corners=False))[0, 0].cpu().numpy()
        if not np.isfinite(probability).all():
            raise FloatingPointError(f"Non-finite prediction: {names[0]}")
        if minmax:
            probability = (probability - probability.min()) / (probability.max() - probability.min() + 1e-8)
        prediction = probability >= threshold
        dice, iou = binary_scores(prediction, target)
        rows.append({"name": names[0], "dice": dice, "iou": iou})
        if out is not None:
            Image.fromarray(prediction.astype(np.uint8)*255).save(out / names[0])
    return rows, {metric: float(np.mean([r[metric] for r in rows])) for metric in ("dice", "iou")}


def save_checkpoint(path, model, config, args, epoch, scores, train, val):
    torch.save({"model": model.state_dict(), "model_config": config.dump(),
                "dataset": "ColonDB", "epoch": epoch, "seed": args.seed,
                "validation": scores, "threshold": args.threshold, "minmax": args.minmax,
                "train_manifest": train.manifest, "val_manifest": val.manifest}, path)


def train(args, run):
    train_ds = ColonDBDataset(args.data_dir, "train", args.img_size, args.augmentation)
    val_ds = ColonDBDataset(args.data_dir, "val", args.img_size)
    check_disjoint(train_ds, val_ds)
    # Do not read the held-out test images or masks during training.
    batches, validation = loader(train_ds, args, True), loader(val_ds, args)
    config = config_for_train(args)
    model = SwinUnet(config, img_size=args.img_size, num_classes=2)
    model.load_from(config)
    model.to(args.device)
    criterion = DiceLoss(2)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.base_lr, momentum=.9, weight_decay=.0001)
    total_steps = args.max_epochs * len(batches)
    persist_json(run / "config.json", {"dataset": "ColonDB", "args": vars(args),
                 "model_config": config.dump(), "train_count": len(train_ds), "val_count": len(val_ds),
                 "train_manifest": train_ds.manifest, "val_manifest": val_ds.manifest,
                 "pretrained_sha256": sha256_file(args.pretrained_weight),
                 "environment": environment_snapshot(torch)})
    best, top, step = -1., [], 0
    with (run / "epoch_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "loss", "val_dice", "val_iou", "lr"])
        writer.writeheader()
        for epoch in range(1, args.max_epochs + 1):
            model.train()
            loss_total, count = 0., 0
            for image, mask, _ in batches:
                image, mask = image.to(args.device), mask.to(args.device)
                logits = model(image)
                loss = .4 * F.cross_entropy(logits, mask) + .6 * criterion(logits, mask, softmax=True)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                step += 1
                for group in optimizer.param_groups:
                    group["lr"] = args.base_lr * (1 - step / total_steps)**.9
                loss_total += loss.item() * len(image)
                count += len(image)
            _, scores = evaluate(model, validation, args.device, args.threshold, args.minmax)
            row = dict(epoch=epoch, loss=loss_total/count, val_dice=scores["dice"],
                       val_iou=scores["iou"], lr=optimizer.param_groups[0]["lr"])
            writer.writerow(row)
            stream.flush()
            logging.info("epoch=%d loss=%.6f val_dice=%.4f%% val_iou=%.4f%% lr=%.8g",
                         epoch, row["loss"], 100*scores["dice"], 100*scores["iou"], row["lr"])
            if scores["dice"] > best:
                best = scores["dice"]
                save_checkpoint(run/"best.pth", model, config, args, epoch, scores, train_ds, val_ds)
            if args.topk_size and 100*scores["dice"] >= args.topk_threshold and (
                    len(top) < args.topk_size or scores["dice"] > top[-1][0]):
                path = run / f"epoch_{epoch:03d}_dice_{100*scores['dice']:.2f}_iou_{100*scores['iou']:.2f}.pth"
                save_checkpoint(path, model, config, args, epoch, scores, train_ds, val_ds)
                top.append((scores["dice"], epoch, path))
                top.sort(key=lambda v: (-v[0], v[1]))
                if len(top) > args.topk_size:
                    top.pop()[2].unlink()
        if args.save_last:
            save_checkpoint(run/"last.pth", model, config, args, epoch, scores, train_ds, val_ds)


def test(args, run):
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    if ckpt.get("dataset") != "ColonDB":
        raise ValueError("Expected a ColonDB checkpoint from this adapter")
    config = CfgNode.load_cfg(ckpt["model_config"])
    config.freeze()
    args.img_size = config.DATA.IMG_SIZE
    threshold = ckpt["threshold"] if args.threshold is None else args.threshold
    minmax = ckpt["minmax"] if args.minmax is None else args.minmax
    ds = ColonDBDataset(args.data_dir, args.split, args.img_size)
    # Check source splits without loading their pixels. Refuse accidental leakage/changed split.
    train_ds = ColonDBDataset(args.data_dir, "train", args.img_size)
    val_ds = ColonDBDataset(args.data_dir, "val", args.img_size)
    check_disjoint(train_ds, val_ds)
    if args.split == "test":
        check_disjoint(train_ds, val_ds, ds)
    if (train_ds.manifest, val_ds.manifest) != (ckpt["train_manifest"], ckpt["val_manifest"]):
        raise ValueError("Train/val filename manifests differ from checkpoint")
    model = SwinUnet(config, img_size=args.img_size, num_classes=2)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(args.device)
    rows, scores = evaluate(model, loader(ds, args), args.device, threshold, minmax,
                            run/"predictions" if args.save_png else None)
    with (run/"metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["name", "dice", "iou"])
        writer.writeheader()
        writer.writerows(rows)
    persist_json(run/"test_summary.json", {"dataset": "ColonDB", "split": args.split,
                 "checkpoint": args.checkpoint, "checkpoint_sha256": sha256_file(args.checkpoint),
                 "epoch": ckpt["epoch"], "seed": ckpt["seed"], "threshold": threshold, "minmax": minmax,
                 "count": len(ds), "manifest": ds.manifest, "metrics": scores,
                 "args": vars(args), "environment": environment_snapshot(torch)})
    logging.info("%s Dice=%.4f%% IoU=%.4f%% (%d images)", args.split, 100*scores["dice"], 100*scores["iou"], len(ds))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "test"])
    p.add_argument("--data-dir", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--cfg", default="configs/swin_tiny_patch4_window7_224_lite.yaml")
    p.add_argument("--pretrained-weight")
    p.add_argument("--checkpoint")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--img-size", type=int, choices=[224], default=224)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--max-epochs", type=int, default=150)
    p.add_argument("--base-lr", type=float, default=.01)
    p.add_argument("--augmentation", type=int, choices=[0,1], default=1)
    p.add_argument("--threshold", type=float)
    p.add_argument("--minmax", type=int, choices=[0,1])
    p.add_argument("--save-last", type=int, choices=[0,1], default=1)
    p.add_argument("--save-png", type=int, choices=[0,1], default=1)
    p.add_argument("--topk-size", type=int, default=6)
    p.add_argument("--topk-threshold", type=float, default=0.)
    args = p.parse_args()
    if args.batch_size < 1 or args.num_workers < 0 or args.max_epochs < 1 or not 0 <= args.seed < 2**32:
        p.error("Invalid batch size, workers, epochs or seed")
    if not math.isfinite(args.base_lr) or args.base_lr <= 0 or args.topk_size < 0 or not 0 <= args.topk_threshold <= 100:
        p.error("Invalid LR or TopK parameters")
    if args.threshold is not None and not 0 < args.threshold < 1:
        p.error("threshold must be between 0 and 1")
    if args.mode == "train":
        if not args.pretrained_weight or not Path(args.pretrained_weight).is_file():
            p.error("Training requires a valid Swin-T pretrained weight")
        args.threshold = .5 if args.threshold is None else args.threshold
        args.minmax = 1 if args.minmax is None else args.minmax
    elif not args.checkpoint:
        p.error("Test requires --checkpoint")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    configure_run_logging(run / (args.mode + ".log"))
    (train if args.mode == "train" else test)(args, run)


if __name__ == "__main__":
    main()
