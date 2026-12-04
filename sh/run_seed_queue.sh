#!/usr/bin/env bash
# Synapse 多随机种子连续调度器。参考 EMCAD sh/run_seed_queue.sh，复用现有单次入口。
# 默认训练队列整体后台运行，按顺序等待每个 seed 真实结束；不修改网络、TopN 或训练协议。
set -euo pipefail
SCRIPT_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/$(basename -- "${BASH_SOURCE[0]}")"
PROJECT_DIR="$(cd -- "$(dirname -- "$SCRIPT_PATH")/.." && pwd)"
# 队列日志根目录：每次调用创建唯一目录，内部记录队列状态和各次运行的准确回执。
QUEUE_LOG_ROOT="${QUEUE_LOG_ROOT:-$PROJECT_DIR/logs}"
# 默认遇到失败立即停止。1 表示已确认任务结束且退出非零时继续；未知退出状态始终停止。
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
# 默认与 EMCAD 一致只训练。1 表示每个 seed 成功训练后调用已有测试入口，固定最终权重。
TEST_AFTER_TRAIN="${TEST_AFTER_TRAIN:-0}"
# 可选实验目的，仅用于记录，不参与模型配置、随机种子或评价规则。
RUN_PURPOSE="${RUN_PURPOSE:-未填写}"
SAVE_LAST="${SAVE_LAST:-0}"
export CONTINUE_ON_ERROR TEST_AFTER_TRAIN RUN_PURPOSE SAVE_LAST
[[ "$SAVE_LAST" =~ ^[01]$ ]] || { echo '[ERROR] SAVE_LAST must be 0 or 1' >&2; exit 2; }
[[ ! ( "$TEST_AFTER_TRAIN" == 1 && "$SAVE_LAST" == 0 ) ]] || { echo '[ERROR] TEST_AFTER_TRAIN=1 requires SAVE_LAST=1' >&2; exit 2; }
[[ "$CONTINUE_ON_ERROR" =~ ^[01]$ && "$TEST_AFTER_TRAIN" =~ ^[01]$ ]] || { echo '[ERROR] switches must be 0 or 1' >&2; exit 2; }
[[ ! ( "$TEST_AFTER_TRAIN" == 1 && "${SMOKE_TEST:-0}" == 1 ) ]] || { echo '[ERROR] Smoke weights cannot be formally tested' >&2; exit 2; }
worker=0
if [[ "${1:-}" == --worker ]]; then
    worker=1; shift
    QUEUE_DIR="${1:?Missing queue directory}"; shift
    [[ -d "$QUEUE_DIR" ]] || exit 2
fi
if (( $# < 2 )) || [[ "${1,,}" != synapse ]]; then
    echo 'Usage: bash sh/run_seed_queue.sh synapse <seed1> [seed2 ...]' >&2; exit 2
fi
shift
# 训练入口会将 seed 传给 Python、NumPy、Torch。预检 NumPy uint32 范围，允许重复种子，按原始输入顺序逐项运行。
seeds=()
for raw in "$@"; do
    [[ "$raw" =~ ^[0-9]{1,10}$ ]] || { echo "[ERROR] Invalid seed: $raw" >&2; exit 2; }
    seed=$((10#$raw))
    (( seed <= 4294967295 )) || { echo "[ERROR] Seed out of range: $raw" >&2; exit 2; }
    seeds+=("$seed")
done
if (( ! worker )); then
    mkdir -p -- "$QUEUE_LOG_ROOT"
    QUEUE_LOG_ROOT="$(cd -- "$QUEUE_LOG_ROOT" && pwd)"
    QUEUE_DIR="$(mktemp -d "$QUEUE_LOG_ROOT/seed_queue_synapse_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
    source "$PROJECT_DIR/background_job.bash"
    # 防止外部遗留的内部等待或回执变量影响队列外层的默认后台提交行为。
    JOB_WAIT_FOR_EXIT=0 JOB_RECEIPT_DIR= launch_background "$QUEUE_DIR/queue.log" "$QUEUE_DIR" bash "$SCRIPT_PATH" --worker "$QUEUE_DIR" synapse "${seeds[@]}"
    exit
fi
cd "$PROJECT_DIR"
# 同一项目、同一 GPU 选择标识的队列互斥。锁文件不删除，进程退出自动释放；
# 只锁队列，不修改单次启动器。锁继承给子进程，队列意外退出时仍可阻止重复队列。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
gpu_key="${CUDA_VISIBLE_DEVICES%%,*}"
[[ "$gpu_key" =~ ^(0|[1-9][0-9]*|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9-]+(/[0-9]+/[0-9]+)?)$ ]] || { echo '[ERROR] Unsupported GPU selector for queue lock' >&2; exit 2; }
command -v flock >/dev/null || { echo '[ERROR] flock is required for queue exclusivity' >&2; exit 125; }
lock_dir="$PROJECT_DIR/logs/.seed_queue_locks"
mkdir -p -- "$lock_dir"
exec 9>"$lock_dir/gpu_${gpu_key//\//_}.lock"
flock -n 9 || { echo "[ERROR] Another seed queue is active for GPU selector $gpu_key" >&2; exit 75; }
# 队列不接管 Conda：单次入口仍自动激活各自配置的环境，其他超参数完整继承。
# 每个队列项（即使 SEED 相同）创建独立实验目录，绝不加载上一项的训练权重。
printf '[QUEUE] dataset=Synapse seeds=%s purpose=%s test_after_train=%s continue_on_error=%s save_last=%s\n' "${seeds[*]}" "$RUN_PURPOSE" "$TEST_AFTER_TRAIN" "$CONTINUE_ON_ERROR" "$SAVE_LAST"
printf 'run_timestamp\tseed\tphase\texit_code\trun_output\tlog_file\n' > "$QUEUE_DIR/status.tsv"
ACTIVE_LAUNCHER=""
stop_queue() {
    echo "[QUEUE] stopping active launcher=${ACTIVE_LAUNCHER:-none}"
    if [[ -n "$ACTIVE_LAUNCHER" ]]; then
        kill -TERM "$ACTIVE_LAUNCHER" 2>/dev/null || true
        wait "$ACTIVE_LAUNCHER" 2>/dev/null || true
    fi
    exit 143
}
trap stop_queue TERM INT
run_phase() {
    local run_timestamp="$1" seed="$2" phase="$3" rc=0 run="" log="" actual=""
    local receipt="$QUEUE_DIR/run_${run_timestamp}_seed_${seed}/$phase"
    shift 3
    # 每项使用实际启动时的秒级时间戳；同一项的训练与测试共用该时间戳。
    mkdir -p -- "$(dirname -- "$receipt")" || return 125
    mkdir -- "$receipt" || return 125
    echo "[QUEUE] start run_timestamp=$run_timestamp seed=$seed phase=$phase time=$(date '+%F %T')"
    # 不是轮询 GPU 占用或猜测 PID：由单次启动器 wait 自己的直接子进程，传回真实状态。
    JOB_WAIT_FOR_EXIT=1 JOB_RECEIPT_DIR="$receipt" SEED="$seed" "$@" &
    ACTIVE_LAUNCHER=$!
    if wait "$ACTIVE_LAUNCHER"; then rc=0; else rc=$?; fi
    ACTIVE_LAUNCHER=""
    if [[ -f "$receipt/run_output" ]]; then
        run="$(cat "$receipt/run_output")"
        if [[ -f "$receipt/log_file" ]]; then log="$(cat "$receipt/log_file")"; fi
        if [[ -s "$run/job.exit_code" ]]; then actual="$(cat "$run/job.exit_code")"; fi
        # 监控进程异常消失时，可能仍有训练进程运行；必须停止队列，不能继续占用同一 GPU。
        if [[ "$actual" != "$rc" ]]; then rc=125; fi
    elif (( rc == 0 )); then
        rc=125
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$run_timestamp" "$seed" "$phase" "$rc" "$run" "$log" >> "$QUEUE_DIR/status.tsv" || return 125
    echo "[QUEUE] end run_timestamp=$run_timestamp seed=$seed phase=$phase exit=$rc run=$run log=$log"
    return "$rc"
}
failed=0
for seed in "${seeds[@]}"; do
    # 在上一项结束后才获取当前启动时间，不在队列提交时提前生成。
    run_timestamp="$(date +%Y%m%d_%H%M%S)"
    # 正常完整训练远超一秒；仅为快速失败或冒烟等同秒情况保留不覆盖保护。
    while [[ -e "$QUEUE_DIR/run_${run_timestamp}_seed_${seed}" ]]; do
        sleep 1
        run_timestamp="$(date +%Y%m%d_%H%M%S)"
    done
    if run_phase "$run_timestamp" "$seed" train bash "$PROJECT_DIR/sh/start_train_synapse.sh"; then
        if [[ "$TEST_AFTER_TRAIN" == 1 ]]; then
            train_dir="$(cat "$QUEUE_DIR/run_${run_timestamp}_seed_${seed}/train/run_output")"
            # 固定最终轮次，不继承外部 CHECKPOINT 或训练切片 DATA_DIR。
            if run_phase "$run_timestamp" "$seed" test env RUN_DIR="$train_dir" CHECKPOINT= DATA_DIR="${VOLUME_PATH:-$PROJECT_DIR/../../../../data/Synapse/test_vol_h5}" bash "$PROJECT_DIR/sh/start_test_synapse.sh"; then
                continue
            else rc=$?; fi
        else
            continue
        fi
    else rc=$?; fi
    failed=1
    if [[ "$rc" == 125 || "$CONTINUE_ON_ERROR" == 0 ]]; then
        echo "[QUEUE] stop after run_timestamp=$run_timestamp seed=$seed exit=$rc"; exit "$rc"
    fi
    echo "[QUEUE] continue after confirmed failure run_timestamp=$run_timestamp seed=$seed exit=$rc"
done
if (( failed )); then echo '[QUEUE] completed with failures'; exit 1; fi
echo '[QUEUE] all seeds completed successfully'
