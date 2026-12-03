#!/usr/bin/env bash
# 从任何目录调用均以仓库根目录为项目锚点；不移动公共数据。
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
# 优先沿用当前已经激活的 Conda Python；可以显式指定其他解释器。
PYTHON_BIN="${PYTHON_BIN:-python}"
# 默认权重与数据都从 Python 的上四级公共路径解析；这里不再拼接 train_npz。
DATA_DIR="${DATA_DIR:-$PROJECT_DIR/../../../../data/Synapse/train_npz}"
LIST_DIR="${LIST_DIR:-$PROJECT_DIR/../../../../data/Synapse/lists/lists_Synapse}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/model_pth}"
CFG="${CFG:-$PROJECT_DIR/configs/swin_tiny_patch4_window7_224_lite.yaml}"
# 采用原作者 README 的 batch=24、150 epoch、初始学习率0.05，而不是 EMCAD 的训练参数。
BATCH_SIZE="${BATCH_SIZE:-24}"
MAX_EPOCHS="${MAX_EPOCHS:-150}"
BASE_LR="${BASE_LR:-0.05}"
SEED="${SEED:-1234}"
NUM_WORKERS="${NUM_WORKERS:-8}"
# SMOKE_TEST=1：仅两个训练 batch 并重载固定权重；不读取12例测试数据；禁止混入正式实验目录。
SMOKE_TEST="${SMOKE_TEST:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# 若给出预训练路径，则经 YACS opts 传给实际模型；缺失权重直接失败。
opts=()
if [[ -n "${PRETRAINED_WEIGHT:-}" ]]; then opts=(--opts MODEL.PRETRAIN_CKPT "$PRETRAINED_WEIGHT"); fi
if [[ "$SMOKE_TEST" == 1 ]]; then opts=(--smoke_test "${opts[@]}"); elif [[ "$SMOKE_TEST" != 0 ]]; then echo 'SMOKE_TEST must be 0 or 1' >&2; exit 2; fi
# 启动前预留实验目录：实际学习率和冒烟 epoch 与 Python 使用同一规则。
command -v "$PYTHON_BIN" >/dev/null
[[ -f "$CFG" ]] || { echo "[ERROR] Missing config: $CFG" >&2; exit 1; }
RUN_DIR="$("$PYTHON_BIN" project_paths.py --output_dir "$OUTPUT_ROOT" --batch_size "$BATCH_SIZE" --max_epochs "$MAX_EPOCHS" --base_lr "$BASE_LR" --seed "$SEED" --smoke_test "$SMOKE_TEST")"
# 与 EMCAD 一致：训练终端完整日志集中到项目根目录 logs，PID 随权重目录。
LOG_DIR="$PROJECT_DIR/logs"
mkdir -p -- "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_Synapse_swin_tiny_lite_img224_bs${BATCH_SIZE}_seed${SEED}_lr${BASE_LR}_ep${MAX_EPOCHS}_smoke${SMOKE_TEST}_$(basename "$RUN_DIR").log"
printf '%s\n' "$LOG_FILE" > "$RUN_DIR/launcher_log_path.txt"
source "$PROJECT_DIR/background_job.bash"
launch_background "$LOG_FILE" "$RUN_DIR" "$PYTHON_BIN" -u train.py --dataset Synapse --cfg "$CFG" --root_path "$DATA_DIR" --list_dir "$LIST_DIR" --output_dir "$OUTPUT_ROOT" --run_dir "$RUN_DIR" --num_classes 9 --img_size 224 --max_epochs "$MAX_EPOCHS" --base_lr "$BASE_LR" --batch_size "$BATCH_SIZE" --seed "$SEED" --num_workers "$NUM_WORKERS" "${opts[@]}"
