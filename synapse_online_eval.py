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


def evaluate(args, model, full):
    # 必须在构造数据加载器之前检查，防止其他数据集误用在线评价。
    if args.dataset != 'Synapse':
        raise ValueError('Online TopN evaluation is exclusive to Synapse')
    # Separate deterministic loader; no augmentation, loss, backward or optimizer.
    dataset = Synapse_dataset(base_dir=args.volume_path, split="test_vol", list_dir=args.list_dir)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    seen, rows = [], []
    start = time.perf_counter()
    with read_only_evaluation(model):
        for sample in loader:
            log_batch_files(sample, "test_vol")
            case = sample["case_name"][0]
            values = test_single_volume(sample["image"], sample["label"], model,
                classes=args.num_classes, patch_size=[args.img_size, args.img_size],
                case=case, test_save_path=None, dice_only=not full, full_metrics=False)
            seen.append(case)
            rows.append(values)
        if len(seen) != 12 or set(seen) != OFFICIAL_CASES["test_vol"]:
            raise RuntimeError("Expected exactly the 12 official test cases")
    data = np.asarray(rows, dtype=np.float64)
    expected = (12, args.num_classes - 1, 2) if full else (12, args.num_classes - 1)
    if data.shape != expected:
        raise RuntimeError("Unexpected evaluation shape: " + str(data.shape))
    elapsed = time.perf_counter() - start
    logging.info("TEST_READ_ONLY_PASS cases=12 metric_mode=%s seconds=%.3f", "dice_hd95" if full else "dice_only", elapsed)
    if not full:
        return float(data.mean()), elapsed
    per_class = data.mean(axis=0)
    mean = finite_json(per_class.mean(axis=0).tolist())
    return {"mean_dice": mean[0], "mean_hd95": mean[1], "metric_names": ["dice", "hd95"], "metric_policy": "author_swin_unet_empty_v1", "undefined_hd95_count": int(np.isnan(data[:,:,1]).sum()),
            "cases": 12, "per_class": dict(zip(ORGAN_NAMES, finite_json(per_class.tolist()))),
            "per_case": dict(zip(seen, finite_json(data.tolist())))}, elapsed


class OnlineTopN:
    def __init__(self, args, snapshot_path):
        # 禁止非 Synapse 数据集创建榜单、历史记录或候选权重。
        if args.dataset != 'Synapse':
            raise ValueError('Online TopN is exclusive to Synapse')
        self.args = args
        self.root = Path(snapshot_path)
        self.board = []
        self.best = float("-inf")
        self.best_name = None
        self.manifest = self.root / "synapse_topk_manifest.json"
        self.full_count = 0
        if args.synapse_topk_enabled:
            write_manifest(self.manifest, self.board, args.synapse_topk_size,
                           args.synapse_topk_dice_threshold)

    def observe(self, epoch, model):
        a = self.args
        if a.dataset != 'Synapse':
            raise ValueError('Online TopN is exclusive to Synapse')
        dice, elapsed = evaluate(a, model, full=False)
        append_csv(self.root / "validation_metrics.csv", {"epoch": epoch, "mean_dice": dice,
                   "selection_split": "test_vol", "elapsed_seconds": elapsed})
        logging.info("TOPN_DICE epoch=%d dice=%.4f%%", epoch, dice * 100)
        append_csv(self.root / "synapse_evaluation_timing.csv", {"epoch": epoch, "phase": "dice_only", "elapsed_seconds": elapsed, "full_evaluation_count": self.full_count})
        if not a.synapse_topk_enabled:
            # Match reference's disabled TopN mode, independent of optional final checkpoint.
            if dice > self.best:
                metrics, full_elapsed = evaluate(a, model, full=True)
                filename = evaluated_checkpoint_name(epoch, metrics, prefix="best")
                self._save(model, self.root / filename)
                index = self.root / "best.json"
                tmp = index.with_suffix(".json.tmp")
                tmp.write_text(json.dumps({"checkpoint": filename, "epoch": epoch, "metrics": metrics}, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
                os.replace(tmp, index)
                if self.best_name and self.best_name != filename:
                    (self.root / self.best_name).unlink()
                self.best_name = filename
                self.best = dice
                return metrics
            return None
        if not should_enter_topk(dice, self.board, a.synapse_topk_size, a.synapse_topk_dice_threshold):
            return
        metrics, full_elapsed = evaluate(a, model, full=True)
        self.full_count += 1
        append_csv(self.root / "synapse_evaluation_timing.csv", {"epoch": epoch, "phase": "candidate_dice_hd95", "elapsed_seconds": full_elapsed, "full_evaluation_count": self.full_count})
        if metrics["mean_dice"] is None or not np.isclose(dice, metrics["mean_dice"], rtol=0, atol=1e-10):
            raise RuntimeError("Dice-only/full evaluation mismatch; inspect determinism")
        filename = evaluated_checkpoint_name(epoch, metrics)
        path = self.root / filename
        if path.exists():
            raise FileExistsError(path)
        self._save(model, path)
        entry = {"epoch": epoch, "rank_dice": dice, **metrics,
                 "selection_split": "test_vol", "checkpoint": filename,
                 "dice_seconds": elapsed, "full_seconds": full_elapsed}
        with (self.root / "synapse_topk_history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
        append_csv(self.root / "synapse_topk_history.csv", {
            k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, dict) else v
            for k, v in entry.items()})
        self.board, evicted = add_topk_entry(self.board, entry, a.synapse_topk_size)
        write_manifest(self.manifest, self.board, a.synapse_topk_size, a.synapse_topk_dice_threshold)
        # Only remove displaced weights generated by this instance, never existing fixed-epoch files.
        for item in evicted:
            old = self.root / item["checkpoint"]
            old.unlink()
            logging.info("TOPN_EVICT %s", old)
        logging.info("TOPN_SAVED epoch=%d %s full_count=%d", epoch, filename, self.full_count)
        return metrics

    @staticmethod
    def _save(model, path):
        temp = path.with_name(path.name + ".tmp")
        torch.save(model.state_dict(), temp)
        os.replace(temp, path)
