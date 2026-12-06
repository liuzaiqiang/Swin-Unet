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


# 训练器负责数据加载、优化器、损失、学习率衰减和 checkpoint。保持2021作者18/12训练样本和固定最终轮次，同时可选在线只读测试榜单；榜单仅作观察，不参与参数优化。
# trainer_synapse 是实际执行梯度更新的训练循环，与 train.py 的配置准备职责分开。每轮读取全部训练切片，前向输出像素级 logits，计算交叉熵与 soft Dice 损失，反向传播并 SGD 更新
# 参数。学习率按全局迭代数多项式衰减。在线评价在12个完整病例上只读执行，决定榜单或最佳权重；不向模型反传测试标签。需要区分：用测试集选 checkpoint 即使没有梯度泄漏，仍然属于测试集模型选择，论文报告时要明确。最
# 后根据 SAVE_LAST 决定是否保存最终轮权重。
def trainer_synapse(args, model, snapshot_path):
    # 当前训练入口仅支持 Synapse；禁止其他数据集进入该专用训练器。
    if args.dataset != 'Synapse':
        raise ValueError('trainer_synapse supports Synapse only')
    from datasets.dataset_synapse import Synapse_dataset, RandomGenerator
    # train.py 已在加载模型前配置日志；不重复添加输出 handler。
    logging.info("TRAINER_ARGS %s", args)
    # 此处使用已经经过 effective_base_lr 缩放的实际学习率，不能再次按 batch 比例缩放。
    base_lr = args.base_lr
    # 取类别数9，DiceLoss 将遍历包括背景在内的全部训练类别。
    num_classes = args.num_classes
    # 总 batch 数等于单卡 batch×GPU 数，当前正式入口仅允许一张卡。
    batch_size = args.batch_size * args.n_gpu
    # max_iterations = args.max_iterations
    # 构造训练数据集，只读取 train.txt 中列出的二维切片。RandomGenerator 对 image 和 label 同步增强并缩放到224；训练不是把完整3D病例直接送入2D网络。
    db_train = Synapse_dataset(base_dir=args.root_path, list_dir=args.list_dir, split="train",
                               transform=transforms.Compose(
                                   [RandomGenerator(output_size=[args.img_size, args.img_size])]))
    print("The length of train set is: {}".format(len(db_train)))

    # 为 DataLoader 各 worker 设置不同 Python random 种子，使不同进程的增强随机序列不完全相同；PyTorch 的 worker 初始化还有自身随机数处理。
    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    # DataLoader 每次返回一批图像及对应标签；shuffle=True 使训练顺序每轮变化。num_workers 控制并行数据加载，不是 CUDA 线程数。
    train_loader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=args.num_workers,
                              # pin_memory 将返回的 CPU 张量放在页锁定内存中，可帮助 CPU 到 GPU 的数据传输，但也占用主机内存。
                              pin_memory=True,
                              worker_init_fn=worker_init_fn)
    # 兼容作者多GPU DataParallel 路径，当前上游单GPU校验使该分支通常不可达。
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    # 切换训练模式，启用训练时 Dropout、DropPath 等行为；它不等同于开启梯度，梯度还取决于 autograd 上下文。
    model.train()
    # CrossEntropyLoss 接收 [B,9,H,W] logits 和 [B,H,W] 整数标签，内部进行 log-softmax；不要先手动 softmax 后再传给它。
    ce_loss = CrossEntropyLoss()
    # 创建本项目 DiceLoss，按类别计算可微软 Dice，训练时包含背景，与最终8器官病例宏平均不同。
    dice_loss = DiceLoss(num_classes)
    # 作者实际使用 SGD，而不是 AdamW；momentum=0.9 保存历史梯度方向以平滑更新，weight_decay=0.0001 为权重衰减。optimizer 持有 model.parameters()，这些才是
    # 被训练更新的参数。SGD 的动量状态与模型参数不同，单独 state_dict 权重并不含优化器状态。
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    # 创建 TensorBoard 日志写入器，用于记录每轮损失和学习率曲线。
    writer = SummaryWriter(snapshot_path + '/log')
    # 全局 batch 迭代数从0开始，不会每轮重新归零。
    iter_num = 0
    # 读取实际最大 epoch 数（smoke 时已被限制为1）。
    max_epoch = args.max_epochs
    # 正式训练遍历所有 batch；smoke 至多2批，仅用于流程验收。
    train_batches = min(2, len(train_loader)) if args.smoke_test else len(train_loader)
    # 训练总迭代数由 epoch 与真实 loader 长度相乘。若2211张切片、batch24，ceil(2211/24)=93，150轮为13950次更新。此分母用于学习率衰减，与 argparse 旧 max_iter
    # ations 默认值无直接关系。
    max_iterations = args.max_epochs * train_batches  # max_epoch = max_iterations // len(trainloader) + 1
    logging.info("{} iterations per epoch. {} max iterations ".format(len(train_loader), max_iterations))
    # 记录实际使用值而非 YAML 中未被训练器使用的分类任务默认值。
    # 保存真正执行的优化器、损失权重、学习率计划、实际 batch 数与参数量，避免论文配置与脚本默认值混淆。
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
    # 创建从0到 max_epoch-1 的 Python range，日志和权重通常以 epoch_num+1 表示人类习惯的从1计数。
    iterator = range(max_epoch)
    # 正式且开启在线评价时构造 OnlineTopN，它管理只读12病例评估、排行榜与权重命名，不参与反向传播。
    observer = OnlineTopN(args, snapshot_path) if args.synapse_online_eval_enabled and not args.smoke_test else None
    logging.info("Protocol: author18-12; SAVE_LAST=%d; online test observation=%s", args.save_last, observer is not None)
    # 外层 epoch 循环；每次执行完整数据训练及后续在线评价。
    for epoch_num in iterator:
        # 记录当前轮开始的单调时钟，用于耗时统计。
        epoch_started = time.perf_counter()
        # 每轮开始确保恢复训练模式，避免前一轮评价留下 eval 状态。
        model.train()
        # 每轮重新累积 Dice loss 数值，不保存上一轮计算图。
        batch_dice_loss = 0
        # 同样初始化 CE 累积量。
        batch_ce_loss = 0
        # islice 允许冒烟测试截取少量 batch；正式模式遍历所有训练 batch，enumerate 提供当前 batch 下标。
        for i_batch, sampled_batch in enumerate(islice(train_loader, train_batches)):
            # 记录数据源加载信息以便排错，不修改张量。
            log_batch_files(sampled_batch, "train")
            # 取 DataLoader 提供的 image 和 label。训练图像通常为 [B,1,224,224]，标签为 [B,224,224]。
            image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            # 将图像和标签迁移至逻辑默认 GPU；标签还需保持类别整数语义。
            image_batch, label_batch = image_batch.cuda(), label_batch.cuda()
            # 进行前向传播。包装类先将单通道复制为3通道，核心网络输出 [B,9,224,224] 原始 logits。训练模式会保留反向传播所需激活，因此 batch 增大时显存开销明显增长。这里没有 argmax，因为 argma
            # x 不可微；损失函数需要保留每类的连续分数。
            outputs = model(image_batch)
            # 计算像素级交叉熵，long() 将标签转换为整型类别索引。CE 主要逐像素衡量真实类别的概率，背景较多时需结合区域重叠损失。
            loss_ce = ce_loss(outputs, label_batch[:].long())
            # 计算 Dice loss；softmax=True 表示在损失内部沿类别通道转成概率，然后与 one-hot 真值求重叠，不做 argmax。
            loss_dice = dice_loss(outputs, label_batch, softmax=True)
            # 最终损失为0.4×CE+0.6×Dice，与作者训练器一致。两项损失均可微，最终梯度是按相同权重组合的梯度；数值越小越好，但训练损失不等于测试 Dice 的1减去总体平均。
            loss = 0.4 * loss_ce + 0.6 * loss_dice
            # 检查 loss 是否有限，遇到 NaN/Inf 立即报错，避免产生无效权重。
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            # 清除上一个 batch 的梯度，PyTorch 默认 backward 会累积梯度，不清除会改变训练策略。
            optimizer.zero_grad()
            # 反向传播依据 autograd 计算 loss 对所有可训练参数的梯度；不直接修改参数值。每层梯度通过残差和 U-Net 跳连反传到编码器。该步骤通常是训练显存开销的主要部分之一。
            loss.backward()
            # 仅冒烟模式检查梯度是否存在、有限，以及至少一个参数是否真实更新；正式训练不增加这些逐参数检查。
            if args.smoke_test:
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                if not grads or not all(torch.isfinite(g).all().item() for g in grads):
                    raise FloatingPointError("Missing or non-finite gradients")
                probe = next((p for p in model.parameters() if p.grad is not None and p.grad.abs().max().item() > 0), None)
                if probe is None:
                    raise RuntimeError("All gradients are zero")
                before = probe.detach().clone()
            # SGD 根据当前梯度、动量与权重衰减更新模型参数。每个 batch 更新一次，因此当前代码没有多 batch 梯度累积。
            optimizer.step()
            if args.smoke_test and torch.equal(before, probe.detach()):
                raise RuntimeError("Smoke test parameter did not update")
            # 多项式学习率衰减：lr=base_lr*(1-iter_num/max_iterations)^0.9。每次 optimizer.step 后更新下一次的学习率；iter_num 从0开始，第一步使用初始学习率。随着训练
            # 推进逐渐减小步长。
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            # 遍历优化器参数组，同步设置学习率；本实现没有独立的编码器和解码器差分学习率。
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            # 增加全局迭代计数，下一批使用新的衰减进度。
            iter_num = iter_num + 1
            # item() 提取 Python 数值用于统计，不保留梯度图。
            batch_dice_loss += loss_dice.item()
            # 累加当前 batch 的交叉熵数值。
            batch_ce_loss += loss_ce.item()
        # 除以本轮实际 batch 数得到 CE 的 batch 均值，不是按每个像素重新加权的全数据均值。
        batch_ce_loss /= train_batches
        # 计算 Dice loss 的 batch 均值。
        batch_dice_loss /= train_batches
        # 用相同0.4/0.6权重得到每轮组合损失，便于日志与曲线比较。
        batch_loss = 0.4 * batch_ce_loss + 0.6 * batch_dice_loss
        # 每轮结束打印训练损失，而不是每个 batch 都输出。
        logging.info('Train epoch: %d : loss : %f, loss_ce: %f, loss_dice: %f' % (
            epoch_num, batch_loss, batch_ce_loss, batch_dice_loss))
        logging.info("EPOCH_RUNTIME epoch=%d iterations=%d lr_last=%.10g train_seconds=%.3f",
                     epoch_num + 1, iter_num, optimizer.param_groups[0]["lr"],
                     time.perf_counter() - epoch_started)
        # 保留原作者非最终轮的固定间隔权重；最后一轮只能由 SAVE_LAST 控制。
        # 在线评价器先计算12个病例的 Dice；只有触发保存时才再计算完整 Dice、HD95 及器官指标。返回 full_metrics 时可以直接用于该轮固定或 Last 权重命名，避免重复推理。没有 observer 时为
        #  None。
        full_metrics = observer.observe(epoch_num + 1, model) if observer is not None else None
        # 原作者式固定轮次权重条件：在后半程且非最终轮、轮次满足50倍数时保存；此类文件独立于 Top-N。保留条件的原始零基/一基比较，不在注释任务中改动。
        if epoch_num < max_epoch - 1 and epoch_num > int(max_epoch / 2) and (epoch_num + 1) % 50 == 0:
            if args.smoke_test:
                filename = "epoch_{}.pth".format(epoch_num)
            else:
                # 本轮未已有完整指标时重新评价一次，以便文件名对应的数值来自同一模型参数。
                if full_metrics is None:
                    full_metrics, _ = evaluate(args, model, full=True)
                # 用实际 epoch、总体 Dice、HD95 和8器官 Dice 生成固定轮次文件名。
                filename = evaluated_checkpoint_name(epoch_num + 1, full_metrics, prefix="fixed")
                # 同时保存详细指标 JSON，文件名四舍五入但原始结果可追溯。
                persist_json(Path(snapshot_path) / (filename + ".metrics.json"), full_metrics)
            snapshot = os.path.join(snapshot_path, filename)
            # 调用原子式权重保存，通过临时文件写完后重命名，避免半写入的 .pth 被误用。
            OnlineTopN._save(model, Path(snapshot))
            logging.info("Saved fixed-epoch checkpoint: %s", snapshot)
        from synapse_topk import append_csv
        # 读取模型第一个参数所在设备，用于后续 CUDA 同步和内存统计。
        device = next(model.parameters()).device
        if device.type == "cuda":
            # 等待此前 CUDA 异步任务完成，避免耗时仅统计任务提交。
            torch.cuda.synchronize(device)
            # 读取 PyTorch 当前已分配张量内存，单位换算为MiB，不是 GPU 总占用。
            allocated = torch.cuda.memory_allocated(device) / 2**20
            # 读取 PyTorch 缓存分配器保留的内存，可能大于当前张量实际占用。
            reserved = torch.cuda.memory_reserved(device) / 2**20
        else:
            allocated = reserved = 0.0
        elapsed = time.perf_counter() - epoch_started
        logging.info("EPOCH_END epoch=%d total_seconds=%.3f gpu_allocated_MiB=%.1f gpu_reserved_MiB=%.1f",
                     epoch_num + 1, elapsed, allocated, reserved)
        # 写入结构化 epoch 指标 CSV，便于绘制损失、学习率、耗时趋势。
        append_csv(Path(snapshot_path) / "epoch_metrics.csv", {
            "epoch": epoch_num + 1, "loss": batch_loss, "loss_ce": batch_ce_loss,
            "loss_dice": batch_dice_loss, "lr": optimizer.param_groups[0]["lr"],
            "total_seconds": elapsed, "gpu_allocated_MiB": allocated, "gpu_reserved_MiB": reserved})
        # TensorBoard 记录组合损失，global_step 使用从1开始的 epoch。
        writer.add_scalar("epoch/loss", batch_loss, epoch_num + 1)
        writer.add_scalar("epoch/loss_ce", batch_ce_loss, epoch_num + 1)
        writer.add_scalar("epoch/loss_dice", batch_dice_loss, epoch_num + 1)
        writer.add_scalar("epoch/lr", optimizer.param_groups[0]["lr"], epoch_num + 1)
        # 将缓存写入日志文件，减少退出时丢失记录的可能。
        writer.flush()

    # 冒烟阶段额外验证序列化与严格重载能否保持输出一致。
    if args.smoke_test:
        model.eval()
        # 关闭梯度记录，在 eval 模式下做参考前向。
        with torch.no_grad():
            reference = model(image_batch[:1]).detach().cpu()
            # 冒烟检查使用内存缓冲区，不绕过 SAVE_LAST 写出最终轮权重。
            # 用内存缓冲区模拟 checkpoint 保存，不污染正式权重目录。
            with io.BytesIO() as buffer:
                torch.save(model.state_dict(), buffer)
                buffer.seek(0)
                smoke_state = torch.load(buffer, map_location='cpu')
            # 严格重载 state_dict，所有参数和 buffer 的键及形状必须匹配。
            model.load_state_dict(smoke_state, strict=True)
            del smoke_state
            restored = model(image_batch[:1]).detach().cpu()
            # 用数值容差对比重载前后的输出，验证保存、加载过程没有破坏模型。
            torch.testing.assert_close(reference, restored, rtol=1e-5, atol=1e-6)
        logging.info("SMOKE TEST: finite gradient, parameter update and strict checkpoint reload checks completed")
    # 关闭 TensorBoard writer，释放文件资源。
    writer.close()
    # 不放在 epoch 循环或 finally 中：异常退出不保存，不逐轮覆盖。
    # SAVE_LAST=1 时保存最终一轮参数，与 Top-N 是否入榜无关；SAVE_LAST=0 不保存。
    if args.save_last:
        if args.smoke_test:
            last_name = "last.pth"
        else:
            # 若最后一轮没有已计算的完整指标，则对固定最终权重进行12病例评估，不需要该轮入榜。
            if full_metrics is None:
                full_metrics, _ = evaluate(args, model, full=True)
            # 以 last_epoch_ 开头生成含总体和各器官真实指标的文件名。
            last_name = evaluated_checkpoint_name(max_epoch, full_metrics, prefix="last")
        snapshot = os.path.join(snapshot_path, last_name)
        # 保存当前最终模型，不重新加载 Top-N 最佳权重，因此 Last 真正对应最后一轮。
        OnlineTopN._save(model, Path(snapshot))
        if not args.smoke_test:
            # last.json 记录实际动态文件名及评估结果，后续 RUN_DIR 自动测试依赖此索引。
            persist_json(Path(snapshot_path) / "last.json", {"checkpoint": last_name, "epoch": max_epoch, "metrics": full_metrics})
        logging.info("LAST_CHECKPOINT_SAVED epoch=%d path=%s", max_epoch, snapshot)
    else:
        logging.info("LAST_CHECKPOINT_SKIPPED SAVE_LAST=0 epoch=%d", max_epoch)
    return "Training Finished!"
