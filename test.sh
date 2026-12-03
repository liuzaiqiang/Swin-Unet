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
# 默认严格加载 config.json 指定的最终轮次权重；不根据测试集指标挑选权重。
opts=()
if [[ -n "${CHECKPOINT:-}" ]]; then opts=(--checkpoint "$CHECKPOINT"); fi
# SAVE_PNG=1 时使用 EMCAD 同款 overlay 函数；默认仅保存无损预测避免磁盘开销。
SAVE_PNG="${SAVE_PNG:-0}"
if [[ "$SAVE_PNG" == 1 ]]; then opts+=(--save_png); elif [[ "$SAVE_PNG" != 0 ]]; then echo 'SAVE_PNG must be 0 or 1' >&2; exit 2; fi
# 启动前校验训练目录和指定权重；每次测试都创建独立输出目录。
command -v "$PYTHON_BIN" >/dev/null
RUN_DIR="$(cd -- "$RUN_DIR" && pwd)"
[[ -f "$RUN_DIR/config.json" ]] || { echo "[ERROR] Missing config.json: $RUN_DIR" >&2; exit 1; }
DEFAULT_CHECKPOINT="$("$PYTHON_BIN" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); c=json.loads((p/"config.json").read_text()); assert c.get("protocol")=="author18-12_fixed_final_epoch" and not c["args"].get("smoke_test"), "Incompatible protocol or smoke run"; print(p/("epoch_%d.pth"%(c["args"]["max_epochs"]-1)))' "$RUN_DIR")"
[[ -f "${CHECKPOINT:-$DEFAULT_CHECKPOINT}" ]] || { echo "[ERROR] Missing checkpoint: ${CHECKPOINT:-$DEFAULT_CHECKPOINT}" >&2; exit 1; }
mkdir -p -- "$RUN_DIR/test"
RESULT_DIR="$(mktemp -d "$RUN_DIR/test/$(date +%Y%m%d%H%M%S)_XXXXXX")"
LOG_FILE="$RESULT_DIR/test.log"
source "$PROJECT_DIR/background_job.bash"
launch_background "$LOG_FILE" "$RESULT_DIR" "$PYTHON_BIN" -u test.py --dataset Synapse --cfg "$CFG" --root_path "$DATA_DIR" --list_dir "$LIST_DIR" --output_dir "$RUN_DIR" --result_dir "$RESULT_DIR" --num_classes 9 --img_size 224 --save_prediction "${opts[@]}"
