"""Online observational ranking, deliberately independent of model optimization."""
import math
import csv
import json
import os
from decimal import Decimal
from pathlib import Path


def validate_topk_config(enabled, size, threshold):
    if enabled not in (0, 1) or isinstance(enabled, bool):
        raise ValueError("synapse_topk_enabled must be 0 or 1")
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("synapse_topk_size must be a positive integer")
    if not math.isfinite(threshold) or not 0 <= threshold <= 100:
        raise ValueError("Dice threshold must be a percentage in [0,100]")


def should_enter_topk(dice, board, size, threshold):
    validate_topk_config(1, size, threshold)
    if not math.isfinite(dice) or not 0 <= dice <= 1:
        return False
    if Decimal(str(dice)) * 100 < Decimal(str(threshold)):
        return False
    return len(board) < size or dice > min(row["rank_dice"] for row in board)


def add_topk_entry(board, entry, size):
    ranked = sorted([*board, entry], key=lambda row: (-row["rank_dice"], row["epoch"]))
    return ranked[:size], ranked[size:]


def candidate_checkpoint_name(epoch, dice, hd95):
    if epoch < 1 or not math.isfinite(dice) or not 0 <= dice <= 1:
        raise ValueError("Invalid candidate epoch or Dice")
    # Undefined surface distances remain explicit; never invent zero HD95.
    if hd95 is not None and (not math.isfinite(hd95) or hd95 < 0):
        raise ValueError("Invalid HD95")
    distance = "nan" if hd95 is None else f"{hd95:.2f}"
    return f"epoch_{epoch:03d}_dice_{dice * 100:.2f}_hd95_{distance}.pth"


def append_csv(path, row):
    with open(path, "a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def write_manifest(path, board, size, threshold):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump({"selection_split": "test_vol", "purpose": "observational_only",
                   "topk_size": size, "dice_threshold_percent": threshold,
                   "ranking_metric": "rank_dice", "metric_policy": "author_swin_unet_empty_v1", "entries": board},
                  stream, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(temp, path)


SYNAPSE_ORGANS = (("Aorta","aorta"),("GB","gallbladder"),("KL","left kidney"),("KR","right kidney"),("Liver","liver"),("PC","pancreas"),("SP","spleen"),("SM","stomach"))

def evaluated_checkpoint_name(epoch, metrics, prefix="epoch"):
    if metrics["cases"] != 12 or len(metrics["per_class"]) != 8:
        raise ValueError("Expected all 12 cases and eight organs")
    base = candidate_checkpoint_name(epoch, metrics["mean_dice"], metrics["mean_hd95"])[:-4]
    if prefix != "epoch":
        base = prefix + "_" + base
    fields = []
    for short, organ in SYNAPSE_ORGANS:
        value = metrics["per_class"][organ][0]
        if value is None or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid organ Dice: " + organ)
        fields.append(f"{short}{value*100:.2f}")
    return base + "_" + "_".join(fields) + ".pth"
