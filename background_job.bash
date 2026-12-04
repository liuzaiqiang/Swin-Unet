# 通用后台启动函数：单次入口默认提交后返回，队列可选择等待真实结束。
launch_background() {
    local log_file="$1" job_dir="$2"
    shift 2
    local pid_file="$job_dir/job.pid" exit_file="$job_dir/job.exit_code"
    local run_id="$job_dir" supervisor_pid=""
    local wait_mode="${JOB_WAIT_FOR_EXIT:-0}" receipt="${JOB_RECEIPT_DIR:-}"
    [[ "$wait_mode" == 0 || "$wait_mode" == 1 ]] || return 2
    command -v nohup >/dev/null || return 125
    [[ ! -e "$pid_file" && ! -e "$exit_file" ]] || {
        echo "[ERROR] Job files already exist: $job_dir" >&2; return 1;
    }
    # 队列使用专属回执文件获取准确的运行目录，而不是从日志猜测最新权重。
    if [[ -n "$receipt" ]]; then
        [[ -d "$receipt" && ! -e "$receipt/run_output" ]] || return 2
        printf '%s\n' "$job_dir" > "$receipt/run_output" || return 125
        printf '%s\n' "$log_file" > "$receipt/log_file" || return 125
    fi
    # Like EMCAD: display actual launch settings and save the same header beside the run.
    # Read only the following explicit parameter names, not arbitrary environment variables.
    local name
    {
        printf '[INFO] START_TIME=%s\n' "$(date '+%F %T %z')"
        printf '[INFO] HOST=%s\n[INFO] WORKDIR=%s\n' "$(hostname)" "$PWD"
        printf '[INFO] RUN_ID=%s\n[INFO] LOG_FILE=%s\n' "$run_id" "$log_file"
        for name in CONDA_BASE CONDA_ENV_PREFIX ENV_NAME CONDA_PREFIX PYTHON_BIN PYTHONNOUSERSITE \
            CUDA_VISIBLE_DEVICES RUN_PURPOSE PROJECT_DIR DATA_DIR VOLUME_PATH LIST_DIR \
            OUTPUT_ROOT RUN_DIR RESULT_DIR CFG PRETRAINED_WEIGHT BATCH_SIZE MAX_EPOCHS \
            BASE_LR SEED NUM_WORKERS SMOKE_TEST SAVE_LAST SYNAPSE_ONLINE_EVAL_ENABLED \
            SYNAPSE_TOPK_ENABLED SYNAPSE_TOPK_SIZE SYNAPSE_TOPK_DICE_THRESHOLD \
            CHECKPOINT DEFAULT_CHECKPOINT RESOLVED_CHECKPOINT SAVE_PNG CONTINUE_ON_ERROR TEST_AFTER_TRAIN; do
            if [[ -v "$name" ]]; then printf '[INFO] %-32s=%s\n' "$name" "${!name}"; fi
        done
        printf '[INFO] COMMAND='; printf '%q ' "$@"; printf '\n'
    } | tee "$job_dir/launch_parameters.log" | tee -a "$log_file" || return 125
    # 等待模式的启动器收到 TERM 时，把信号转交自己的监控子进程并等待退出。
    if [[ "$wait_mode" == 1 ]]; then
        trap 'if [[ -n "$supervisor_pid" ]]; then kill -TERM "$supervisor_pid" 2>/dev/null || true; wait "$supervisor_pid" 2>/dev/null || true; fi; exit 143' TERM INT
    fi
    nohup env RUN_ID="$run_id" bash -c '
        pid_file="$1"; exit_file="$2"; shift 2
        child=""
        publish_exit() {
            printf "%s\n" "$1" > "$exit_file.tmp" || return 125
            mv -- "$exit_file.tmp" "$exit_file" || return 125
            printf "[INFO] JOB_END_TIME=%s JOB_EXIT_CODE=%s\n" "$(date "+%F %T %z")" "$1"
        }
        terminate() {
            if [[ -n "$child" ]]; then
                kill -TERM "$child" 2>/dev/null || true
                wait "$child" 2>/dev/null || true
            fi
            publish_exit 143
            exit 143
        }
        trap terminate TERM INT
        "$@" &
        child=$!
        if ! printf "%s\n" "$child" > "$pid_file.tmp" || ! mv -- "$pid_file.tmp" "$pid_file"; then
            terminate
        fi
        printf "[INFO] WORKER_PID=%s WORKER_START_TIME=%s\n" "$child" "$(date "+%F %T %z")"
        wait "$child"
        rc=$?
        publish_exit "$rc" || exit 125
        exit "$rc"
    ' background-supervisor "$pid_file" "$exit_file" "$@" >> "$log_file" 2>&1 < /dev/null &
    supervisor_pid=$!
    if ! printf '%s\n' "$supervisor_pid" > "$job_dir/supervisor.pid"; then
        kill -TERM "$supervisor_pid" 2>/dev/null || true
        wait "$supervisor_pid" 2>/dev/null || true
        return 125
    fi
    printf '[INFO] RUN_OUTPUT=%s\n[INFO] LOG_FILE=%s\n[INFO] PID_FILE=%s\n[INFO] EXIT_CODE_FILE=%s\n' "$job_dir" "$log_file" "$pid_file" "$exit_file"
    if [[ "$wait_mode" == 1 ]]; then
        local rc=0
        if wait "$supervisor_pid"; then rc=0; else rc=$?; fi
        trap - TERM INT
        if [[ ! -s "$exit_file" ]] || [[ "$(cat "$exit_file")" != "$rc" ]]; then
            echo "[ERROR] Missing or inconsistent worker exit status: $job_dir" >&2
            return 125
        fi
        return "$rc"
    fi
    # 单次启动仍只等待 PID 发布，不等待训练/测试结束。
    local i
    for ((i=0; i<50; i++)); do
        [[ -s "$pid_file" ]] && break
        kill -0 "$supervisor_pid" 2>/dev/null || break
        sleep 0.02
    done
    if [[ -s "$pid_file" ]]; then
        printf '[INFO] PID=%s\n' "$(cat "$pid_file")"
    else
        echo "[ERROR] Background worker did not publish PID; stopping supervisor; inspect $log_file" >&2
        kill -TERM "$supervisor_pid" 2>/dev/null || true
        wait "$supervisor_pid" 2>/dev/null || true
        return 125
    fi
    if [[ -s "$exit_file" ]]; then
        local rc
        rc="$(cat "$exit_file")"
        printf '[INFO] Worker already exited: %s\n' "$rc"
        return "$rc"
    fi
    printf '[INFO] SUPERVISOR_PID=%s\n[INFO] Background task submitted; inspect log/exit code for actual outcome.\n' "$supervisor_pid"
}


# 预检发生在运行目录预留之前；失败时仍保存独立日志，不假装已启动 Python。
report_preflight_failure() {
    local kind="$1" path="$2" reason="$3" failure_log
    local message="[ERROR] FILE_LOAD_FAIL kind=$kind path=$path stage=launcher_preflight error=$reason"
    printf '%s\n' "$message" >&2
    if mkdir -p -- "$PROJECT_DIR/logs" &&
       failure_log="$(mktemp --suffix=.log "$PROJECT_DIR/logs/launch_failure_$(date +%Y%m%d_%H%M%S)_XXXXXX")"; then
        printf '[INFO] TIME=%s\n%s\n' "$(date '+%F %T %z')" "$message" > "$failure_log" || return 1
        printf '[INFO] FAILURE_LOG=%s\n' "$failure_log" >&2
    fi
}
