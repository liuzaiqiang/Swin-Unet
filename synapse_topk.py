"""Online observational ranking, deliberately independent of model optimization."""
import math
import csv
import json
import os
from decimal import Decimal
from pathlib import Path


# 校验 Top-N 相关配置：开关必须0或1、容量为正整数、Dice 门槛用百分制0..100。该函数不接触神经网络参数。
def validate_topk_config(enabled, size, threshold):
    if enabled not in (0, 1) or isinstance(enabled, bool):
        raise ValueError("synapse_topk_enabled must be 0 or 1")
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("synapse_topk_size must be a positive integer")
    if not math.isfinite(threshold) or not 0 <= threshold <= 100:
        raise ValueError("Dice threshold must be a percentage in [0,100]")


# 判断轻量 Dice 是否值得做完整评估及保存权重。先排除无效分数，再检查百分制门槛；未满榜时允许入榜，满榜时必须严格超过当前最低 Dice。用未四舍五入的原始值比较，不使用文件名显示值。
def should_enter_topk(dice, board, size, threshold):
    validate_topk_config(1, size, threshold)
    if not math.isfinite(dice) or not 0 <= dice <= 1:
        return False
    # Decimal(str(dice))*100 与百分制阈值比较，避免简单浮点乘法造成边界判断偏差。
    if Decimal(str(dice)) * 100 < Decimal(str(threshold)):
        return False
    # 榜单未满或新分数严格超过最低分才入榜；相同 Dice 不挤掉已有候选。
    return len(board) < size or dice > min(row["rank_dice"] for row in board)


# 插入新候选后按 Dice 降序排列，平分时优先较早 epoch。
def add_topk_entry(board, entry, size):
    ranked = sorted([*board, entry], key=lambda row: (-row["rank_dice"], row["epoch"]))
    # 返回保留前 N 项以及其余淘汰项，由外部负责真实文件保存和删除。
    return ranked[:size], ranked[size:]


# 生成基础权重名称，含一基 epoch、百分制 Dice、网格 HD95。文件名只显示两位小数，排名仍用原始精度。
def candidate_checkpoint_name(epoch, dice, hd95):
    if epoch < 1 or not math.isfinite(dice) or not 0 <= dice <= 1:
        raise ValueError("Invalid candidate epoch or Dice")
    # Undefined surface distances remain explicit; never invent zero HD95.
    if hd95 is not None and (not math.isfinite(hd95) or hd95 < 0):
        raise ValueError("Invalid HD95")
    # HD95 未定义时显示 nan；正常距离保留两位小数。
    distance = "nan" if hd95 is None else f"{hd95:.2f}"
    # 例如 epoch_150_dice_79.13_hd95_21.55.pth；:03d 是至少三位整数补零。
    return f"epoch_{epoch:03d}_dice_{dice * 100:.2f}_hd95_{distance}.pth"


# 向 CSV 追加行，文件为空时先写字段表头，不覆盖旧历史。
def append_csv(path, row):
    with open(path, "a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


# 写入实际榜单 manifest，明确指标口径、容量、门槛和来源。用临时文件再替换保证索引不会部分写入。
def write_manifest(path, board, size, threshold):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump({"selection_split": "test_vol", "purpose": "observational_only",
                   "topk_size": size, "dice_threshold_percent": threshold,
                   "ranking_metric": "rank_dice", "metric_policy": "author_swin_unet_empty_v1", "entries": board},
                  stream, ensure_ascii=False, indent=2, allow_nan=False)
    # 在同目录原子替换正式 JSON 文件。
    os.replace(temp, path)


# 文件名器官顺序固定为 Aorta、GB、KL、KR、Liver、PC、SP、SM，分别对应1..8前景标签；背景不进入命名。
SYNAPSE_ORGANS = (("Aorta","aorta"),("GB","gallbladder"),("KL","left kidney"),("KR","right kidney"),("Liver","liver"),("PC","pancreas"),("SP","spleen"),("SM","stomach"))

# 根据完整评估记录生成实际 checkpoint 文件名。要求12病例与8器官都存在，按器官名称查找 Dice 而非依赖字典任意排列。Top-N 用 epoch_，Best、Last 和固定轮次分别添加相应前缀。所有 Di
# ce 转为百分制保留两位小数，HD95 保持网格距离；原始指标保存在 JSON/CSV 中。
def evaluated_checkpoint_name(epoch, metrics, prefix="epoch"):
    # 拒绝不完整的病例或器官结果，防止用冒烟或部分测试结果命名正式权重。
    if metrics["cases"] != 12 or len(metrics["per_class"]) != 8:
        raise ValueError("Expected all 12 cases and eight organs")
    # 先生成基础名称，去掉末尾.pth，以便拼接器官字段。
    base = candidate_checkpoint_name(epoch, metrics["mean_dice"], metrics["mean_hd95"])[:-4]
    if prefix != "epoch":
        # 非普通候选类型在名称前加入 best、last 或 fixed。
        base = prefix + "_" + base
    fields = []
    # 依照规定的缩写和器官名称顺序逐一处理。
    for short, organ in SYNAPSE_ORGANS:
        # per_class[organ] 的第0项为 Dice，第1项为 HD95，不要拿错索引。
        value = metrics["per_class"][organ][0]
        # 检查器官 Dice 是否有限且处于0..1。
        if value is None or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid organ Dice: " + organ)
        # 将百分制 Dice 紧接器官缩写，不加冒号或百分号。
        fields.append(f"{short}{value*100:.2f}")
    # 用下划线拼接所有器官字段并恢复.pth扩展名。
    return base + "_" + "_".join(fields) + ".pth"
