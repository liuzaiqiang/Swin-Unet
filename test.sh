#!/usr/bin/env bash
# 必须显式传入已训练的唯一 Run 目录，防止自动选错权重。
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_DIR="${RUN_DIR:?Set RUN_DIR to exact training run directory}"
DATA_DIR="${DATA_DIR:-$PROJECT_DIR/../../../../data/Synapse/test_vol_h5}"
LIST_DIR="${LIST_DIR:-$PROJECT_DIR/../../../../data/Synapse/lists/lists_Synapse}"
CFG="${CFG:-$PROJECT_DIR/configs/swin_tiny_patch4_window7_224_lite.yaml}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# 默认严格加载 best_model.pth，禁止寻找其他 epoch 作为替代。
opts=()
if [[ -n "${CHECKPOINT:-}" ]]; then opts=(--checkpoint "$CHECKPOINT"); fi
# 旧参数名 is_savenii 保留兼容，当前实际保存无损 NPZ，未伪造 NIfTI spacing。
exec "$PYTHON_BIN" test.py --dataset Synapse --cfg "$CFG" --root_path "$DATA_DIR" --list_dir "$LIST_DIR" --output_dir "$RUN_DIR" --num_classes 9 --img_size 224 --is_savenii "${opts[@]}"
