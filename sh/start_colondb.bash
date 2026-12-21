#!/usr/bin/env bash
# Shared ColonDB launcher. CLI environment assignments override defaults.
set -euo pipefail
mode="${1:?train or test}"; shift
[[ "$mode" == train || "$mode" == test ]] || exit 2
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/background_job.bash"
source "$PROJECT_DIR/conda_env.bash"
CONDA_BASE="${CONDA_BASE:-}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
ENV_NAME="${ENV_NAME:-swin_unet}"
activate_project_env
PYTHON_BIN="${PYTHON_BIN:-$CONDA_ENV_PREFIX/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_DIR/../../../../data/polyp/target}"
DATA_DIR="${DATA_DIR:-$DATA_ROOT/ColonDB}"
DATA_DIR="$(cd -- "$DATA_DIR" && pwd)"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/model_pth}"
CFG="${CFG:-$PROJECT_DIR/configs/swin_tiny_patch4_window7_224_lite.yaml}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-1234}"
NUM_WORKERS="${NUM_WORKERS:-8}"
mkdir -p "$PROJECT_DIR/logs"
common=(--data-dir "$DATA_DIR" --device "$DEVICE" --seed "$SEED" --num-workers "$NUM_WORKERS")
if [[ "$mode" == train ]]; then
    [[ "${SMOKE_TEST:-0}" == 0 ]] || { echo 'ColonDB: use a separate synthetic data directory for smoke testing' >&2; exit 2; }
    PRETRAINED_WEIGHT="${PRETRAINED_WEIGHT:-$PROJECT_DIR/../../../../pretrained_pth/swin/swin_tiny_patch4_window7_224.pth}"
    [[ -f "$PRETRAINED_WEIGHT" && -f "$CFG" ]] || { report_preflight_failure pretrained_or_config "$PRETRAINED_WEIGHT / $CFG" "Missing input"; exit 1; }
    for split in train val; do
        [[ -d "$DATA_DIR/$split/images" && -d "$DATA_DIR/$split/masks" ]] || { echo "Missing $DATA_DIR/$split/images or masks" >&2; exit 1; }
    done
    BATCH_SIZE="${BATCH_SIZE:-8}"
    MAX_EPOCHS="${MAX_EPOCHS:-150}"
    BASE_LR="${BASE_LR:-0.01}"
    IMG_SIZE="${IMG_SIZE:-224}"
    AUGMENTATION="${AUGMENTATION:-1}"
    SAVE_LAST="${SAVE_LAST:-1}"
    TOPK_SIZE="${TOPK_SIZE:-6}"
    TOPK_DICE_THRESHOLD="${TOPK_DICE_THRESHOLD:-0}"
    THRESHOLD="${THRESHOLD:-0.5}"
    POLYP_MINMAX="${POLYP_MINMAX:-1}"
    [[ "$SEED" =~ ^[0-9]{1,10}$ && "$IMG_SIZE" == 224 ]] || { echo 'Invalid seed or IMG_SIZE (must be 224)' >&2; exit 2; }
    mkdir -p "$OUTPUT_ROOT/ColonDB"
    OUTPUT_ROOT="$(cd -- "$OUTPUT_ROOT" && pwd)"
    while :; do
        RUN_DIR="$OUTPUT_ROOT/ColonDB/$(date +%Y%m%d%H%M%S)_seed${SEED}"
        if mkdir "$RUN_DIR" 2>/dev/null; then break; fi
        [[ -d "$RUN_DIR" ]] || { echo "Cannot create $RUN_DIR" >&2; exit 1; }
        sleep 1
    done
    LOG_FILE="$(mktemp "$PROJECT_DIR/logs/train_ColonDB_$(basename "$RUN_DIR")_XXXXXX.log")"
    launch_background "$LOG_FILE" "$RUN_DIR" "$PYTHON_BIN" -u colondb.py train "${common[@]}" \
        --run-dir "$RUN_DIR" --cfg "$CFG" --pretrained-weight "$PRETRAINED_WEIGHT" \
        --img-size "$IMG_SIZE" --batch-size "$BATCH_SIZE" --max-epochs "$MAX_EPOCHS" --base-lr "$BASE_LR" \
        --augmentation "$AUGMENTATION" --save-last "$SAVE_LAST" --topk-size "$TOPK_SIZE" \
        --topk-threshold "$TOPK_DICE_THRESHOLD" --threshold "$THRESHOLD" --minmax "$POLYP_MINMAX"
else
    SPLIT="${SPLIT:-test}"
    CHECKPOINT="${CHECKPOINT:-}"
    if [[ -z "$CHECKPOINT" ]]; then
        CHECKPOINT="${RUN_DIR:?Specify CHECKPOINT or RUN_DIR}/best.pth"
    fi
    [[ "$SPLIT" == test || "$SPLIT" == val ]] || { echo 'SPLIT must be val or test' >&2; exit 2; }
    [[ -f "$CHECKPOINT" ]] || { report_preflight_failure checkpoint "$CHECKPOINT" "Missing checkpoint"; exit 1; }
    CHECKPOINT="$(realpath -- "$CHECKPOINT")"
    SAVE_PNG="${SAVE_PNG:-1}"
    opts=()
    [[ -z "${THRESHOLD:-}" ]] || opts+=(--threshold "$THRESHOLD")
    [[ -z "${POLYP_MINMAX:-}" ]] || opts+=(--minmax "$POLYP_MINMAX")
    mkdir -p "$(dirname "$CHECKPOINT")/$SPLIT"
    RESULT_DIR="$(mktemp -d "$(dirname "$CHECKPOINT")/$SPLIT/$(date +%Y%m%d%H%M%S)_XXXXXX")"
    LOG_FILE="$(mktemp "$PROJECT_DIR/logs/${SPLIT}_ColonDB_$(basename "$(dirname "$CHECKPOINT")")_$(basename "$RESULT_DIR")_XXXXXX.log")"
    launch_background "$LOG_FILE" "$RESULT_DIR" "$PYTHON_BIN" -u colondb.py test "${common[@]}" \
        --run-dir "$RESULT_DIR" --checkpoint "$CHECKPOINT" --split "$SPLIT" --save-png "$SAVE_PNG" "${opts[@]}"
fi
