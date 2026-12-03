# 通用后台启动函数：由 train.sh/test.sh source，不作为独立任务入口。
# 使用 nohup 抵抗 SSH 断开，子进程实际 PID 和退出码分别记录。
launch_background() {
    local log_file="$1" job_dir="$2"
    shift 2
    local pid_file="$job_dir/job.pid" exit_file="$job_dir/job.exit_code"
    local run_id="$job_dir"
    command -v nohup >/dev/null
    [[ ! -e "$pid_file" && ! -e "$exit_file" ]] || {
        echo "[ERROR] Job files already exist: $job_dir" >&2; return 1;
    }
    {
        printf '[INFO] RUN_ID=%s\n[INFO] CUDA_VISIBLE_DEVICES=%s\n' "$run_id" "${CUDA_VISIBLE_DEVICES:-}"
        printf '[INFO] CONDA_BASE=%s\n[INFO] CONDA_ENV_PREFIX=%s\n' "${CONDA_BASE:-}" "${CONDA_ENV_PREFIX:-}"
        printf '[INFO] COMMAND='; printf '%q ' "$@"; printf '\n'
    } >> "$log_file"
    # supervisor 等待 Python 结束并写退出码；job.pid 是实际 Python PID，不是 supervisor PID。
    nohup env RUN_ID="$run_id" bash -c '
        pid_file="$1"; exit_file="$2"; shift 2
        "$@" &
        child=$!
        printf "%s\n" "$child" > "$pid_file.tmp"
        mv -- "$pid_file.tmp" "$pid_file"
        wait "$child"
        rc=$?
        printf "%s\n" "$rc" > "$exit_file.tmp"
        mv -- "$exit_file.tmp" "$exit_file"
        printf "[INFO] JOB_EXIT_CODE=%s\n" "$rc"
        exit "$rc"
    ' background-supervisor "$pid_file" "$exit_file" "$@" >> "$log_file" 2>&1 < /dev/null &
    local supervisor_pid=$!
    printf '%s\n' "$supervisor_pid" > "$job_dir/supervisor.pid"
    # 等待 PID 文件写入（通常立即完成），不等待训练/测试任务结束。
    local i
    for ((i=0; i<50; i++)); do
        [[ -s "$pid_file" ]] && break
        kill -0 "$supervisor_pid" 2>/dev/null || break
        sleep 0.02
    done
    printf '[INFO] RUN_OUTPUT=%s\n[INFO] LOG_FILE=%s\n[INFO] PID_FILE=%s\n[INFO] EXIT_CODE_FILE=%s\n' "$job_dir" "$log_file" "$pid_file" "$exit_file"
    if [[ -s "$pid_file" ]]; then
        printf '[INFO] PID=%s\n' "$(cat "$pid_file")"
    else
        printf '[ERROR] Background worker did not publish PID; inspect %s\n' "$log_file" >&2
        return 1
    fi
    if [[ -s "$exit_file" ]]; then
        local rc
        rc="$(cat "$exit_file")"
        printf '[INFO] Worker already exited: %s\n' "$rc"
        return "$rc"
    fi
    printf '[INFO] SUPERVISOR_PID=%s\n[INFO] Background task submitted; inspect log/exit code for actual outcome.\n' "$supervisor_pid"
}
