import logging
import io
import os
import random
import sys
import math
from itertools import islice

import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from utils import DiceLoss
from synapse_online_eval import OnlineTopN, evaluate
from synapse_topk import evaluated_checkpoint_name
from run_metadata import persist_json
from file_load_audit import log_batch_files
from pathlib import Path
import time


# 学习注释：训练器负责数据加载、优化器、损失、学习率衰减和 checkpoint。保持2021作者18/12训练样本和固定最终轮次，同时可选在线只读测试榜单；榜单仅作观察，不参与参数优化。
def trainer_synapse(args, model, snapshot_path):
    # 当前训练入口仅支持 Synapse；禁止其他数据集进入该专用训练器。
    if args.dataset != 'Synapse':
        raise ValueError('trainer_synapse supports Synapse only')
    from datasets.dataset_synapse import Synapse_dataset, RandomGenerator
    # train.py 已在加载模型前配置日志；不重复添加输出 handler。
    logging.info("TRAINER_ARGS %s", args)
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu
    # max_iterations = args.max_iterations
    db_train = Synapse_dataset(base_dir=args.root_path, list_dir=args.list_dir, split="train",
                               transform=transforms.Compose(
                                   [RandomGenerator(output_size=[args.img_size, args.img_size])]))
    print("The length of train set is: {}".format(len(db_train)))

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    train_loader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=args.num_workers,
                              pin_memory=True,
                              worker_init_fn=worker_init_fn)
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()
    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    writer = SummaryWriter(snapshot_path + '/log')
    iter_num = 0
    max_epoch = args.max_epochs
    train_batches = min(2, len(train_loader)) if args.smoke_test else len(train_loader)
    max_iterations = args.max_epochs * train_batches  # max_epoch = max_iterations // len(trainloader) + 1
    logging.info("{} iterations per epoch. {} max iterations ".format(len(train_loader), max_iterations))
    # 记录实际使用值而非 YAML 中未被训练器使用的分类任务默认值。
    persist_json(Path(snapshot_path) / "training_runtime.json", {
        "train_samples": len(db_train), "train_batches_per_epoch": train_batches,
        "loader_batches": len(train_loader), "effective_batch_size": batch_size,
        "epochs": max_epoch, "actual_max_iterations": max_iterations,
        "optimizer": type(optimizer).__name__,
        "optimizer_defaults": optimizer.defaults,
        "loss": {"cross_entropy_weight": 0.4, "dice_weight": 0.6},
        "lr_schedule": {"type": "polynomial", "power": 0.9, "base_lr": base_lr},
        "amp_used": False, "num_workers": args.num_workers,
        "parameters_total": sum(p.numel() for p in model.parameters()),
        "parameters_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "online_eval_enabled": bool(args.synapse_online_eval_enabled and not args.smoke_test),
        "online_eval_split": "test_vol",
    })
    iterator = range(max_epoch)
    observer = OnlineTopN(args, snapshot_path) if args.synapse_online_eval_enabled and not args.smoke_test else None
    logging.info("Protocol: author18-12; SAVE_LAST=%d; online test observation=%s", args.save_last, observer is not None)
    for epoch_num in iterator:
        epoch_started = time.perf_counter()
        model.train()
        batch_dice_loss = 0
        batch_ce_loss = 0
        for i_batch, sampled_batch in enumerate(islice(train_loader, train_batches)):
            log_batch_files(sampled_batch, "train")
            image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            image_batch, label_batch = image_batch.cuda(), label_batch.cuda()
            outputs = model(image_batch)
            loss_ce = ce_loss(outputs, label_batch[:].long())
            loss_dice = dice_loss(outputs, label_batch, softmax=True)
            loss = 0.4 * loss_ce + 0.6 * loss_dice
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            optimizer.zero_grad()
            loss.backward()
            if args.smoke_test:
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                if not grads or not all(torch.isfinite(g).all().item() for g in grads):
                    raise FloatingPointError("Missing or non-finite gradients")
                probe = next((p for p in model.parameters() if p.grad is not None and p.grad.abs().max().item() > 0), None)
                if probe is None:
                    raise RuntimeError("All gradients are zero")
                before = probe.detach().clone()
            optimizer.step()
            if args.smoke_test and torch.equal(before, probe.detach()):
                raise RuntimeError("Smoke test parameter did not update")
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1
            batch_dice_loss += loss_dice.item()
            batch_ce_loss += loss_ce.item()
        batch_ce_loss /= train_batches
        batch_dice_loss /= train_batches
        batch_loss = 0.4 * batch_ce_loss + 0.6 * batch_dice_loss
        logging.info('Train epoch: %d : loss : %f, loss_ce: %f, loss_dice: %f' % (
            epoch_num, batch_loss, batch_ce_loss, batch_dice_loss))
        logging.info("EPOCH_RUNTIME epoch=%d iterations=%d lr_last=%.10g train_seconds=%.3f",
                     epoch_num + 1, iter_num, optimizer.param_groups[0]["lr"],
                     time.perf_counter() - epoch_started)
        # 保留原作者非最终轮的固定间隔权重；最后一轮只能由 SAVE_LAST 控制。
        full_metrics = observer.observe(epoch_num + 1, model) if observer is not None else None
        if epoch_num < max_epoch - 1 and epoch_num > int(max_epoch / 2) and (epoch_num + 1) % 50 == 0:
            if args.smoke_test:
                filename = "epoch_{}.pth".format(epoch_num)
            else:
                if full_metrics is None:
                    full_metrics, _ = evaluate(args, model, full=True)
                filename = evaluated_checkpoint_name(epoch_num + 1, full_metrics, prefix="fixed")
                persist_json(Path(snapshot_path) / (filename + ".metrics.json"), full_metrics)
            snapshot = os.path.join(snapshot_path, filename)
            OnlineTopN._save(model, Path(snapshot))
            logging.info("Saved fixed-epoch checkpoint: %s", snapshot)
        from synapse_topk import append_csv
        device = next(model.parameters()).device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            allocated = torch.cuda.memory_allocated(device) / 2**20
            reserved = torch.cuda.memory_reserved(device) / 2**20
        else:
            allocated = reserved = 0.0
        elapsed = time.perf_counter() - epoch_started
        logging.info("EPOCH_END epoch=%d total_seconds=%.3f gpu_allocated_MiB=%.1f gpu_reserved_MiB=%.1f",
                     epoch_num + 1, elapsed, allocated, reserved)
        append_csv(Path(snapshot_path) / "epoch_metrics.csv", {
            "epoch": epoch_num + 1, "loss": batch_loss, "loss_ce": batch_ce_loss,
            "loss_dice": batch_dice_loss, "lr": optimizer.param_groups[0]["lr"],
            "total_seconds": elapsed, "gpu_allocated_MiB": allocated, "gpu_reserved_MiB": reserved})
        writer.add_scalar("epoch/loss", batch_loss, epoch_num + 1)
        writer.add_scalar("epoch/loss_ce", batch_ce_loss, epoch_num + 1)
        writer.add_scalar("epoch/loss_dice", batch_dice_loss, epoch_num + 1)
        writer.add_scalar("epoch/lr", optimizer.param_groups[0]["lr"], epoch_num + 1)
        writer.flush()

    if args.smoke_test:
        model.eval()
        with torch.no_grad():
            reference = model(image_batch[:1]).detach().cpu()
            # 冒烟检查使用内存缓冲区，不绕过 SAVE_LAST 写出最终轮权重。
            with io.BytesIO() as buffer:
                torch.save(model.state_dict(), buffer)
                buffer.seek(0)
                smoke_state = torch.load(buffer, map_location='cpu')
            model.load_state_dict(smoke_state, strict=True)
            del smoke_state
            restored = model(image_batch[:1]).detach().cpu()
            torch.testing.assert_close(reference, restored, rtol=1e-5, atol=1e-6)
        logging.info("SMOKE TEST: finite gradient, parameter update and strict checkpoint reload checks completed")
    writer.close()
    # 不放在 epoch 循环或 finally 中：异常退出不保存，不逐轮覆盖。
    if args.save_last:
        if args.smoke_test:
            last_name = "last.pth"
        else:
            if full_metrics is None:
                full_metrics, _ = evaluate(args, model, full=True)
            last_name = evaluated_checkpoint_name(max_epoch, full_metrics, prefix="last")
        snapshot = os.path.join(snapshot_path, last_name)
        OnlineTopN._save(model, Path(snapshot))
        if not args.smoke_test:
            persist_json(Path(snapshot_path) / "last.json", {"checkpoint": last_name, "epoch": max_epoch, "metrics": full_metrics})
        logging.info("LAST_CHECKPOINT_SAVED epoch=%d path=%s", max_epoch, snapshot)
    else:
        logging.info("LAST_CHECKPOINT_SKIPPED SAVE_LAST=0 epoch=%d", max_epoch)
    return "Training Finished!"
