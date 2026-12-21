#!/usr/bin/env bash
# Synapse / ColonDB 多随机种子连续调度器。参考 EMCAD sh/run_seed_queue.sh，复用现有单次入口。
# 默认训练队列整体后台运行，按顺序等待每个 seed 真实结束；不修改网络、TopN 或训练协议。
# 启用严格模式；每个种子的非零退出通过显式 wait 分支处理，不让未处理错误悄悄忽略。
set -euo pipefail
# 解析当前队列脚本的绝对路径，因为后台 worker 要重新调用同一个脚本。
SCRIPT_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/$(basename -- "${BASH_SOURCE[0]}")"
# 从 sh/ 目录向上一级获得项目根，后续所有训练入口采用绝对路径。
PROJECT_DIR="$(cd -- "$(dirname -- "$SCRIPT_PATH")/.." && pwd)"
# 队列日志根目录：每次调用创建唯一目录，内部记录队列状态和各次运行的准确回执。
# 队列管理日志根目录，默认项目 logs。
QUEUE_LOG_ROOT="${QUEUE_LOG_ROOT:-$PROJECT_DIR/logs}"
# 默认遇到失败立即停止。1 表示已确认任务结束且退出非零时继续；未知退出状态始终停止。
# CONTINUE_ON_ERROR=0 遇到失败停止后续种子；1表示确认失败后允许继续，但不把失败当成功。
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
# 默认与 EMCAD 一致只训练。1 表示每个 seed 成功训练后调用已有测试入口，固定最终权重。
# TEST_AFTER_TRAIN 控制每个种子训练完成后是否立刻做独立测试，默认只训练；启用时以固定最终权重测试。
TEST_AFTER_TRAIN="${TEST_AFTER_TRAIN:-0}"
# 可选实验目的，仅用于记录，不参与模型配置、随机种子或评价规则。
# 用户可为本队列填写实验目的，方便与训练结果关联。
RUN_PURPOSE="${RUN_PURPOSE:-未填写}"
# 是否保留最后一轮权重。若需要自动测试，必须有 Last。
SAVE_LAST="${SAVE_LAST:-1}"
# export 使后台 worker 及其训练、测试子进程继承配置。
export CONTINUE_ON_ERROR TEST_AFTER_TRAIN RUN_PURPOSE SAVE_LAST
# 校验 SAVE_LAST 只能0或1。
[[ "$SAVE_LAST" =~ ^[01]$ ]] || { echo '[ERROR] SAVE_LAST must be 0 or 1' >&2; exit 2; }
# 自动测试依赖最后轮权重，因此拒绝 TEST_AFTER_TRAIN=1 与 SAVE_LAST=0 的冲突组合。
[[ ! ( "$TEST_AFTER_TRAIN" == 1 && "$SAVE_LAST" == 0 ) ]] || { echo '[ERROR] TEST_AFTER_TRAIN=1 requires SAVE_LAST=1' >&2; exit 2; }
# 检查两个队列开关均为0/1。
[[ "$CONTINUE_ON_ERROR" =~ ^[01]$ && "$TEST_AFTER_TRAIN" =~ ^[01]$ ]] || { echo '[ERROR] switches must be 0 or 1' >&2; exit 2; }
# 拒绝自动测试冒烟权重，防止流程检查结果混入正式实验。
[[ ! ( "$TEST_AFTER_TRAIN" == 1 && "${SMOKE_TEST:-0}" == 1 ) ]] || { echo '[ERROR] Smoke weights cannot be formally tested' >&2; exit 2; }
# 默认当前为队列外层启动器，不是后台 worker。
worker=0
# --worker 表示由队列启动器重新执行的内部模式，用户通常不应手动传入。
if [[ "${1:-}" == --worker ]]; then
    # 设置 worker 标志并移除控制参数。
    worker=1; shift
    # 读取已有的队列目录并继续处理剩余位置参数。
    QUEUE_DIR="${1:?Missing queue directory}"; shift
    # 确认 worker 接收到的管理目录存在。
    [[ -d "$QUEUE_DIR" ]] || exit 2
fi
# 至少需要数据集名和一个随机种子。
if (( $# < 2 )) || [[ "${1,,}" != synapse && "${1,,}" != colondb ]]; then
    echo 'Usage: bash sh/run_seed_queue.sh {synapse|colondb} <seed1> [seed2 ...]' >&2; exit 2
fi
dataset="${1,,}"
# 删除数据集位置参数，剩余参数全是种子。
shift
# 训练入口会将 seed 传给 Python、NumPy、Torch。预检 NumPy uint32 范围，允许重复种子，按原始输入顺序逐项运行。
# 初始化种子数组，后续保持用户输入顺序。
seeds=()
# 逐个解析种子，不使用去重操作，因此允许相同种子重复排队。
for raw in "$@"; do
    # 仅接受1到10位十进制数字，提前拒绝非法输入。
    [[ "$raw" =~ ^[0-9]{1,10}$ ]] || { echo "[ERROR] Invalid seed: $raw" >&2; exit 2; }
    # 10# 强制按十进制转换，避免前导0被 Bash 当八进制。
    seed=$((10#$raw))
    # 检查随机种子落在 NumPy 常见32位无符号范围。
    (( seed <= 4294967295 )) || { echo "[ERROR] Seed out of range: $raw" >&2; exit 2; }
    # 依次追加到数组，不改变顺序。
    seeds+=("$seed")
done
# 外层启动器创建独立队列并后台提交；worker 则直接进入执行循环。
if (( ! worker )); then
    mkdir -p -- "$QUEUE_LOG_ROOT"
    QUEUE_LOG_ROOT="$(cd -- "$QUEUE_LOG_ROOT" && pwd)"
    # mktemp 生成带时间戳和随机后缀的队列目录，多个任务可并存。
    QUEUE_DIR="$(mktemp -d "$QUEUE_LOG_ROOT/seed_queue_${dataset}_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
    # 引入共用后台启动器及退出码监督逻辑。
    source "$PROJECT_DIR/background_job.bash"
    # 防止外部遗留的内部等待或回执变量影响队列外层的默认后台提交行为。
    # 启动整个队列 worker 到后台，JOB_WAIT_FOR_EXIT=0 使用户终端立即返回。队列内部单个训练阶段将另外使用等待模式。
    JOB_WAIT_FOR_EXIT=0 JOB_RECEIPT_DIR= launch_background "$QUEUE_DIR/queue.log" "$QUEUE_DIR" bash "$SCRIPT_PATH" --worker "$QUEUE_DIR" "$dataset" "${seeds[@]}"
    # 外层启动器结束，后台队列继续运行。
    exit
fi
# worker 切换到项目根。
cd "$PROJECT_DIR"
# 不限制不同队列使用同一 GPU；队列内部仍严格串行。
# 导出统一的 GPU 选择，后续种子继承同一张卡。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# 队列不接管 Conda：单次入口仍自动激活各自配置的环境，其他超参数完整继承。
# 每个队列项（即使 SEED 相同）创建独立实验目录，绝不加载上一项的训练权重。
# 打印种子顺序及队列开关，帮助确认实际执行计划。
printf '[QUEUE] dataset=%s seeds=%s purpose=%s test_after_train=%s continue_on_error=%s save_last=%s\n' "$dataset" "${seeds[*]}" "$RUN_PURPOSE" "$TEST_AFTER_TRAIN" "$CONTINUE_ON_ERROR" "$SAVE_LAST"
# 创建 status.tsv 表头，记录每个阶段退出码和真实日志路径。
printf 'run_timestamp\tseed\tphase\texit_code\trun_output\tlog_file\n' > "$QUEUE_DIR/status.tsv"
# 记录当前活跃的启动器 PID，方便接收终止信号时转发。
ACTIVE_LAUNCHER=""
# 定义队列终止处理函数：有正在运行的任务时向其发送TERM并等待退出。
stop_queue() {
    echo "[QUEUE] stopping active launcher=${ACTIVE_LAUNCHER:-none}"
    if [[ -n "$ACTIVE_LAUNCHER" ]]; then
        # 只终止当前活跃启动器，不按模型名随意杀死其他进程。
        kill -TERM "$ACTIVE_LAUNCHER" 2>/dev/null || true
        # 等待当前任务退出，避免停止队列后遗留未知任务。
        wait "$ACTIVE_LAUNCHER" 2>/dev/null || true
    fi
    exit 143
}
# 注册 TERM、INT 信号处理，使主动停止时执行清理。
trap stop_queue TERM INT
# run_phase 是一次训练或测试阶段的执行封装，输入时间戳、随机种子、阶段名和具体命令；返回真实退出状态。
run_phase() {
    # 使用 local 局部变量，避免不同 seed 阶段之间误共享临时状态。
    local run_timestamp="$1" seed="$2" phase="$3" rc=0 run="" log="" actual=""
    # 每次 seed 的阶段收据目录，包含实际输出路径及日志路径。
    local receipt="$QUEUE_DIR/run_${run_timestamp}_seed_${seed}/$phase"
    shift 3
    # 每项使用实际启动时的秒级时间戳；同一项的训练与测试共用该时间戳。
    # 准备收据父目录；失败返回125表示任务管理错误，而非模型指标。
    mkdir -p -- "$(dirname -- "$receipt")" || return 125
    mkdir -- "$receipt" || return 125
    echo "[QUEUE] start run_timestamp=$run_timestamp seed=$seed phase=$phase time=$(date '+%F %T')"
    # 不是轮询 GPU 占用或猜测 PID：由单次启动器 wait 自己的直接子进程，传回真实状态。
    # 核心串行机制：JOB_WAIT_FOR_EXIT=1 要求启动器持续等待真实 Python 完成，SEED 覆盖当前任务随机种子；后台执行后由下一行保存PID并 wait。
    JOB_WAIT_FOR_EXIT=1 JOB_RECEIPT_DIR="$receipt" SEED="$seed" "$@" &
    # $! 是刚启动的阶段启动器 PID。
    ACTIVE_LAUNCHER=$!
    # wait 阻塞直到当前阶段结束，再取得返回码；因此不会同时开始下一个种子的训练。
    if wait "$ACTIVE_LAUNCHER"; then rc=0; else rc=$?; fi
    ACTIVE_LAUNCHER=""
    # 读取启动器生成的收据，定位实际训练或测试结果目录。
    if [[ -f "$receipt/run_output" ]]; then
        run="$(cat "$receipt/run_output")"
        if [[ -f "$receipt/log_file" ]]; then log="$(cat "$receipt/log_file")"; fi
        # 读取监督器落盘的真实任务退出码。
        if [[ -s "$run/job.exit_code" ]]; then actual="$(cat "$run/job.exit_code")"; fi
        # 监控进程异常消失时，可能仍有训练进程运行；必须停止队列，不能继续占用同一 GPU。
        # 若监督器记录与 wait 返回不一致则设125，防止误判成功。
        if [[ "$actual" != "$rc" ]]; then rc=125; fi
    elif (( rc == 0 )); then
        rc=125
    fi
    # 追加阶段结果到 status.tsv，可直接查看各 seed 是否成功及日志路径。
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$run_timestamp" "$seed" "$phase" "$rc" "$run" "$log" >> "$QUEUE_DIR/status.tsv" || return 125
    echo "[QUEUE] end run_timestamp=$run_timestamp seed=$seed phase=$phase exit=$rc run=$run log=$log"
    # 返回该阶段最终退出码，交由队列循环决定是否继续。
    return "$rc"
}
failed=0
# 按输入顺序逐个种子训练，重复种子也会独立执行。
for seed in "${seeds[@]}"; do
    # 在上一项结束后才获取当前启动时间，不在队列提交时提前生成。
    # 为当前 seed 获取秒级时间戳。
    run_timestamp="$(date +%Y%m%d_%H%M%S)"
    # 正常完整训练远超一秒；仅为快速失败或冒烟等同秒情况保留不覆盖保护。
    # 若同秒同种子目录已存在，等待下一秒重新命名，不覆盖历史任务。
    while [[ -e "$QUEUE_DIR/run_${run_timestamp}_seed_${seed}" ]]; do
        sleep 1
        run_timestamp="$(date +%Y%m%d_%H%M%S)"
    done
    # 先执行该种子的训练，并等待真实完成；只在成功时考虑后续测试。
    if run_phase "$run_timestamp" "$seed" train bash "$PROJECT_DIR/sh/start_train_${dataset}.sh"; then
        # 只有启用 TEST_AFTER_TRAIN 才自动进入独立测试。
        if [[ "$TEST_AFTER_TRAIN" == 1 ]]; then
            # 从训练收据读取真实输出目录，而不是搜索最近修改的权重。
            train_dir="$(cat "$QUEUE_DIR/run_${run_timestamp}_seed_${seed}/train/run_output")"
            # 固定最终轮次，不继承外部 CHECKPOINT 或训练切片 DATA_DIR。
            # 传入 RUN_DIR 自动解析 Last，清空 CHECKPOINT 避免继承旧权重；DATA_DIR 改为完整病例目录。
            if [[ "$dataset" == colondb ]]; then
                test_command=(env CHECKPOINT="$train_dir/last.pth" SPLIT=test bash "$PROJECT_DIR/sh/start_test_colondb.sh")
            else
                test_command=(env RUN_DIR="$train_dir" CHECKPOINT= DATA_DIR="${VOLUME_PATH:-$PROJECT_DIR/../../../../data/Synapse/test_vol_h5}" bash "$PROJECT_DIR/sh/start_test_synapse.sh")
            fi
            if run_phase "$run_timestamp" "$seed" test "${test_command[@]}"; then
                continue
            else rc=$?; fi
        else
            continue
        fi
    else rc=$?; fi
    # 任何阶段失败都标记队列存在失败任务。
    failed=1
    # 任务管理错误125必须停止；其他失败按 CONTINUE_ON_ERROR 决定。
    if [[ "$rc" == 125 || "$CONTINUE_ON_ERROR" == 0 ]]; then
        echo "[QUEUE] stop after run_timestamp=$run_timestamp seed=$seed exit=$rc"; exit "$rc"
    fi
    echo "[QUEUE] continue after confirmed failure run_timestamp=$run_timestamp seed=$seed exit=$rc"
done
# 队列有失败即返回非零退出码，即使允许其他种子继续。
if (( failed )); then echo '[QUEUE] completed with failures'; exit 1; fi
# 只有所有种子阶段成功才打印完成信息。
echo '[QUEUE] all seeds completed successfully'
