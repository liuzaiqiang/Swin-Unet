"""Two-pass evaluation on the official 12 cases, for trajectory observation only."""
import json
import logging
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from datasets.dataset_synapse import Synapse_dataset
from evaluation_guard import read_only_evaluation
from synapse_topk import (append_csv, write_manifest, should_enter_topk,
                          add_topk_entry, evaluated_checkpoint_name)
from utils import test_single_volume
from project_paths import OFFICIAL_CASES, ORGAN_NAMES
from file_load_audit import log_batch_files


def finite_json(value):
    """Strict JSON: undefined surface distances are null, never fabricated zeros."""
    if isinstance(value, list):
        return [finite_json(item) for item in value]
    return float(value) if np.isfinite(value) else None


# 在线观察在每轮结束后对官方12个测试病例只读评价。full=False 时仅计算轻量 Dice，用于判断是否入榜；full=True 时计算每个病例8个器官的 Dice/HD95，为权重命名提供实际指标。这里 full 
# 不等同于独立测试中的 full_metrics=True（后者还输出 IoU/ASSD）；当前代码明确传 full_metrics=False。每次重新构造测试 loader，batch=1、workers=0，避免预取
# 大体积导致共享内存压力。请注意，虽然不执行梯度更新，使用测试集筛选最优权重仍然属于测试集模型选择。
def evaluate(args, model, full, organ_out=None):
    # 必须在构造数据加载器之前检查，防止其他数据集误用在线评价。
    if args.dataset != 'Synapse':
        raise ValueError('Online TopN evaluation is exclusive to Synapse')
    # Separate deterministic loader; no augmentation, loss, backward or optimizer.
    # 按 test_vol 清单创建完整病例数据集，不加载二维训练切片。
    dataset = Synapse_dataset(base_dir=args.volume_path, split="test_vol", list_dir=args.list_dir)
    # 每次加载一个病例、保持列表顺序且不使用多进程预取。
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    seen, rows = [], []
    start = time.perf_counter()
    # 进入只读评估保护，切换 eval、关闭梯度并在退出时检查权重与 buffer 不变、恢复随机数状态。
    with read_only_evaluation(model):
        for sample in loader:
            log_batch_files(sample, "test_vol")
            case = sample["case_name"][0]
            # 逐病例调用二维切片推理并堆回3D，test_save_path=None 禁止输出图片，dice_only 根据 full 取反。
            values = test_single_volume(sample["image"], sample["label"], model,
                classes=args.num_classes, patch_size=[args.img_size, args.img_size],
                case=case, test_save_path=None, dice_only=not full, full_metrics=False)
            seen.append(case)
            rows.append(values)
        # 检查实际病例数量和集合同时与官方测试病例一致，防止重复或缺失病例进入榜单。
        if len(seen) != 12 or set(seen) != OFFICIAL_CASES["test_vol"]:
            raise RuntimeError("Expected exactly the 12 official test cases")
    # 将病例列表转换为float64数组，便于按明确维度计算均值。
    data = np.asarray(rows, dtype=np.float64)
    # 轻量结果为[12,8]，完整为[12,8,2]，最后轴分别是 Dice、HD95。
    expected = (12, args.num_classes - 1, 2) if full else (12, args.num_classes - 1)
    if data.shape != expected:
        raise RuntimeError("Unexpected evaluation shape: " + str(data.shape))
    elapsed = time.perf_counter() - start
    logging.info("TEST_READ_ONLY_PASS cases=12 metric_mode=%s seconds=%.3f", "dice_hd95" if full else "dice_only", elapsed)
    # 轻量路径返回所有病例与器官的 Dice 宏平均以及耗时。
    if not full:
        if organ_out is not None:organ_out.extend(data.mean(axis=0).tolist())
        return float(data.mean()), elapsed
    # 沿病例轴求平均，得到每个器官的两项指标。
    per_class = data.mean(axis=0)
    # 再沿8个前景器官轴求平均得到总体指标；finite_json 将不可用非有限数转换为 None。
    mean = finite_json(per_class.mean(axis=0).tolist())
    # 返回总体、指标口径、每类和每病例数据。文件名由 per_class 中按器官名称取对应 Dice。
    return {"mean_dice": mean[0], "mean_hd95": mean[1], "metric_names": ["dice", "hd95"], "metric_policy": "author_swin_unet_empty_v1", "undefined_hd95_count": int(np.isnan(data[:,:,1]).sum()),
            "cases": 12, "per_class": dict(zip(ORGAN_NAMES, finite_json(per_class.tolist()))),
            "per_case": dict(zip(seen, finite_json(data.tolist())))}, elapsed


# OnlineTopN 是实验权重管理器，不是神经网络层。它持有参数配置、当前榜单、历史最佳值及保存路径，训练器在每轮末尾调用 observe。
class OnlineTopN:
    def __init__(self, args, snapshot_path):
        # 禁止非 Synapse 数据集创建榜单、历史记录或候选权重。
        if args.dataset != 'Synapse':
            raise ValueError('Online TopN is exclusive to Synapse')
        self.args = args
        self.root = Path(snapshot_path)
        # 初始化空榜单；正式候选达到阈值时再加入。
        self.board = []
        # 历史最佳初始为负无穷，第一条有效 Dice 可成为最佳。
        self.best = float("-inf")
        self.best_name = None
        self.manifest = self.root / "synapse_topk_manifest.json"
        self.full_count = 0
        # 开启 Top-N 时先写空 manifest，记录容量、门槛与评价口径。
        if args.synapse_topk_enabled:
            write_manifest(self.manifest, self.board, args.synapse_topk_size,
                           args.synapse_topk_dice_threshold)

    # 每轮观察函数先进行轻量评估，再按保存策略决定是否进行完整评估及写权重。
    def observe(self, epoch, model):
        a = self.args
        if a.dataset != 'Synapse':
            raise ValueError('Online TopN is exclusive to Synapse')
        # 在完整12病例上计算轻量 Dice，得到排序分数及耗时。
        organ_dice=[]
        dice, elapsed = evaluate(a, model, full=False, organ_out=organ_dice)
        from research_diagnostics import append_epoch
        append_epoch(self.root,epoch,ORGAN_NAMES,organ_dice,scope='shared_test_vol')
        # 持久化每轮 Dice 轨迹，并明确来源是 test_vol，不是独立验证集。
        append_csv(self.root / "validation_metrics.csv", {"epoch": epoch, "mean_dice": dice,
                   "selection_split": "test_vol", "elapsed_seconds": elapsed})
        logging.info("TOPN_DICE epoch=%d dice=%.4f%%", epoch, dice * 100)
        append_csv(self.root / "synapse_evaluation_timing.csv", {"epoch": epoch, "phase": "dice_only", "elapsed_seconds": elapsed, "full_evaluation_count": self.full_count})
        # 关闭 Top-N 时仍可保存历史最优 Best，只保留刷新历史最高的权重。
        if not a.synapse_topk_enabled:
            # Match reference's disabled TopN mode, independent of optional final checkpoint.
            # 严格大于历史最优才刷新，平分不替换。
            if dice > self.best:
                # 为了给 Best 文件名补齐 HD95 与器官 Dice，执行完整评估。
                metrics, full_elapsed = evaluate(a, model, full=True)
                filename = evaluated_checkpoint_name(epoch, metrics, prefix="best")
                # 先保存新的权重，再更新索引并移除旧 Best。
                self._save(model, self.root / filename)
                index = self.root / "best.json"
                tmp = index.with_suffix(".json.tmp")
                # 写入临时 best.json，记录真实文件名、epoch 和详细指标。
                tmp.write_text(json.dumps({"checkpoint": filename, "epoch": epoch, "metrics": metrics}, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
                # 原子替换索引，防止读到未写完的 JSON。
                os.replace(tmp, index)
                if self.best_name and self.best_name != filename:
                    # 删除旧的 Best 文件；此逻辑不影响 Top-N 之外的固定轮次或 Last。
                    (self.root / self.best_name).unlink()
                self.best_name = filename
                self.best = dice
                return metrics
            return None
        # 只有轻量 Dice 满足门槛且榜单未满或超过最差分数，才触发昂贵完整评估。
        if not should_enter_topk(dice, self.board, a.synapse_topk_size, a.synapse_topk_dice_threshold):
            return
        # 同一轮同一参数执行完整 Dice/HD95 评估。
        metrics, full_elapsed = evaluate(a, model, full=True)
        self.full_count += 1
        append_csv(self.root / "synapse_evaluation_timing.csv", {"epoch": epoch, "phase": "candidate_dice_hd95", "elapsed_seconds": full_elapsed, "full_evaluation_count": self.full_count})
        # 核对两次评价 Dice 在数值容差内一致，若不一致说明随机性或评价路径可能异常，不能静默保存错配文件名。
        if metrics["mean_dice"] is None or not np.isclose(dice, metrics["mean_dice"], rtol=0, atol=1e-10):
            raise RuntimeError("Dice-only/full evaluation mismatch; inspect determinism")
        # 使用总体和八器官指标生成动态文件名。
        filename = evaluated_checkpoint_name(epoch, metrics)
        path = self.root / filename
        if path.exists():
            raise FileExistsError(path)
        # 先保存实际模型参数，随后构造对应的榜单条目。
        self._save(model, path)
        # 记录用于排名的轻量 Dice、完整指标、实际 checkpoint、来源和耗时。
        entry = {"epoch": epoch, "rank_dice": dice, **metrics,
                 "selection_split": "test_vol", "checkpoint": filename,
                 "dice_seconds": elapsed, "full_seconds": full_elapsed}
        # JSONL 追加每次入榜历史，即使旧权重后来淘汰仍可追溯。
        with (self.root / "synapse_topk_history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
        # 将同一条历史信息写入 CSV；嵌套字典编码为JSON文本。
        append_csv(self.root / "synapse_topk_history.csv", {
            k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, dict) else v
            for k, v in entry.items()})
        # 按真实 Dice 排序并返回新榜单与被淘汰条目。
        self.board, evicted = add_topk_entry(self.board, entry, a.synapse_topk_size)
        # 先更新 manifest，再删除被淘汰权重，避免榜单引用已经删除的文件。
        write_manifest(self.manifest, self.board, a.synapse_topk_size, a.synapse_topk_dice_threshold)
        # Only remove displaced weights generated by this instance, never existing fixed-epoch files.
        # 逐个清理不再属于 Top-N 的权重文件，历史记录不删除。
        for item in evicted:
            old = self.root / item["checkpoint"]
            old.unlink()
            logging.info("TOPN_EVICT %s", old)
        logging.info("TOPN_SAVED epoch=%d %s full_count=%d", epoch, filename, self.full_count)
        # 将已计算完整指标返回 trainer，使固定轮次和 Last 有机会直接复用。
        return metrics

    @staticmethod
    # 权重保存工具仅写模型 state_dict，不包含优化器、调度器或完整断点恢复状态。
    def _save(model, path):
        # 先写同目录临时文件，避免正式文件被部分写入。
        temp = path.with_name(path.name + ".tmp")
        torch.save(model.state_dict(), temp)
        # 写完后原子重命名为最终路径。
        os.replace(temp, path)
