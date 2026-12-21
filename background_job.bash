# 通用后台启动函数：单次入口默认提交后返回，队列可选择等待真实结束。
# 后台任务统一监督入口。它接收日志文件、唯一任务目录和待执行命令，创建监督进程，并保存实际 worker PID、真实退出码及启动参数。单次训练/测试默认后台返回，队列则等待真实完成。注意 Shell 提交成功与 Pyth
# on 执行成功是不同概念，必须检查 job.exit_code。
launch_background() {
    # 读取日志路径与任务目录。
    local log_file="$1" job_dir="$2"
    # 移除前两个管理参数，剩下的 "$@" 是实际命令及其参数。
    shift 2
    # 分别记录真实 worker PID 与退出码，不将监督器PID误当作Python PID。
    local pid_file="$job_dir/job.pid" exit_file="$job_dir/job.exit_code"
    # RUN_ID 使用任务目录标识本次运行，便于进程审计。
    local run_id="$job_dir" supervisor_pid=""
    # JOB_WAIT_FOR_EXIT=1 为同步等待模式；JOB_RECEIPT_DIR 用于队列取得实际输出与日志路径。
    local wait_mode="${JOB_WAIT_FOR_EXIT:-0}" receipt="${JOB_RECEIPT_DIR:-}"
    # 只允许合法等待模式。
    [[ "$wait_mode" == 0 || "$wait_mode" == 1 ]] || return 2
    # 检查系统是否存在 nohup。
    command -v nohup >/dev/null || return 125
    # 若任务目录已有PID或退出记录则拒绝覆盖，避免不同实验相互污染。
    [[ ! -e "$pid_file" && ! -e "$exit_file" ]] || {
        echo "[ERROR] Job files already exist: $job_dir" >&2; return 1;
    }
    # 队列使用专属回执文件获取准确的运行目录，而不是从日志猜测最新权重。
    # 有收据目录说明由队列启动，需要把本次真实结果目录及日志路径传回队列。
    if [[ -n "$receipt" ]]; then
        [[ -d "$receipt" && ! -e "$receipt/run_output" ]] || return 2
        # 记录实际任务目录，自动测试不必猜测最新运行。
        printf '%s\n' "$job_dir" > "$receipt/run_output" || return 125
        # 记录实际日志路径。
        printf '%s\n' "$log_file" > "$receipt/log_file" || return 125
    fi
    # Like EMCAD: display actual launch settings and save the same header beside the run.
    # Read only the following explicit parameter names, not arbitrary environment variables.
    local name
    # 将启动时间、主机、工作目录、环境变量及完整命令集中写入启动日志。
    {
        printf '[INFO] START_TIME=%s\n' "$(date '+%F %T %z')"
        printf '[INFO] HOST=%s\n[INFO] WORKDIR=%s\n' "$(hostname)" "$PWD"
        printf '[INFO] RUN_ID=%s\n[INFO] LOG_FILE=%s\n' "$run_id" "$log_file"
        # 此 for 循环的参数列表使用反斜杠续行，统一记录与模型、数据、GPU及Top-N相关的实际环境变量。
        for name in CONDA_BASE CONDA_ENV_PREFIX ENV_NAME CONDA_PREFIX PYTHON_BIN PYTHONNOUSERSITE \
            CUDA_VISIBLE_DEVICES RUN_PURPOSE PROJECT_DIR DATA_DIR VOLUME_PATH LIST_DIR \
            OUTPUT_ROOT RUN_DIR RESULT_DIR CFG PRETRAINED_WEIGHT BATCH_SIZE MAX_EPOCHS \
            BASE_LR SEED NUM_WORKERS SMOKE_TEST SAVE_LAST SYNAPSE_ONLINE_EVAL_ENABLED \
            SYNAPSE_TOPK_ENABLED SYNAPSE_TOPK_SIZE SYNAPSE_TOPK_DICE_THRESHOLD \
            CHECKPOINT DEFAULT_CHECKPOINT RESOLVED_CHECKPOINT SAVE_PNG CONTINUE_ON_ERROR TEST_AFTER_TRAIN \
            DATA_ROOT DEVICE IMG_SIZE AUGMENTATION TOPK_SIZE TOPK_DICE_THRESHOLD THRESHOLD POLYP_MINMAX SPLIT; do
            # 仅打印当前 Shell 已定义的变量，间接展开 ${!name} 取得其值。
            if [[ -v "$name" ]]; then printf '[INFO] %-32s=%s\n' "$name" "${!name}"; fi
        done
        # printf %q 保留Shell转义格式，便于以后准确理解和复现启动命令。
        printf '[INFO] COMMAND='; printf '%q ' "$@"; printf '\n'
    # 同时持久化启动参数文件并追加到任务主日志，任一写入失败返回125。
    } | tee "$job_dir/launch_parameters.log" | tee -a "$log_file" || return 125
    # 等待模式的启动器收到 TERM 时，把信号转交自己的监控子进程并等待退出。
    # 同步等待模式注册终止处理，负责把停止信号转交监督器。
    if [[ "$wait_mode" == 1 ]]; then
        trap 'if [[ -n "$supervisor_pid" ]]; then kill -TERM "$supervisor_pid" 2>/dev/null || true; wait "$supervisor_pid" 2>/dev/null || true; fi; exit 143' TERM INT
    fi
    # 下面 nohup 启动内嵌的独立 Bash 监督进程。它启动真实命令、写入子PID、wait 取得退出码，随后原子发布 job.exit_code；即使正常 Python traceback 不出现，也能根据退出码区分成
    # 功、常规失败和系统信号。该多行单引号字符串属于一个命令整体，注释不插入字符串内部，以保持原执行文本完全一致。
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
    # $! 保存外层刚启动的监督进程 PID，不是实际Python PID。
    supervisor_pid=$!
    # 将监督器 PID 单独持久化；写失败时终止该监督器。
    if ! printf '%s\n' "$supervisor_pid" > "$job_dir/supervisor.pid"; then
        kill -TERM "$supervisor_pid" 2>/dev/null || true
        wait "$supervisor_pid" 2>/dev/null || true
        return 125
    fi
    # 打印本次结果路径、日志路径、真实 PID 文件和退出码文件位置。
    printf '[INFO] RUN_OUTPUT=%s\n[INFO] LOG_FILE=%s\n[INFO] PID_FILE=%s\n[INFO] EXIT_CODE_FILE=%s\n' "$job_dir" "$log_file" "$pid_file" "$exit_file"
    # 同步模式等待监督器完成后再返回给队列。
    if [[ "$wait_mode" == 1 ]]; then
        local rc=0
        # wait 获取监督器返回码，并保留非零状态。
        if wait "$supervisor_pid"; then rc=0; else rc=$?; fi
        trap - TERM INT
        # 监督器退出码必须与真实 worker 落盘值一致，否则无法确认任务成功。
        if [[ ! -s "$exit_file" ]] || [[ "$(cat "$exit_file")" != "$rc" ]]; then
            echo "[ERROR] Missing or inconsistent worker exit status: $job_dir" >&2
            return 125
        fi
        # 返回真实确认后的退出状态。
        return "$rc"
    fi
    # 单次启动仍只等待 PID 发布，不等待训练/测试结束。
    # 异步模式下短暂等待监督器发布真实 worker PID，避免用户误把监督器当作训练进程。
    local i
    for ((i=0; i<50; i++)); do
        # 真实 PID 文件存在时停止轮询。
        [[ -s "$pid_file" ]] && break
        # kill -0 仅检查进程是否存在，不发送终止信号。
        kill -0 "$supervisor_pid" 2>/dev/null || break
        # 短暂休眠避免忙轮询。
        sleep 0.02
    done
    # 读取并打印真正的 worker PID。
    if [[ -s "$pid_file" ]]; then
        printf '[INFO] PID=%s\n' "$(cat "$pid_file")"
    else
        # 若监督器未发布PID，则明确报错并停止它，避免未知后台任务。
        echo "[ERROR] Background worker did not publish PID; stopping supervisor; inspect $log_file" >&2
        kill -TERM "$supervisor_pid" 2>/dev/null || true
        wait "$supervisor_pid" 2>/dev/null || true
        return 125
    fi
    # 若任务已很快结束，读取其退出码，不误报已成功启动。
    if [[ -s "$exit_file" ]]; then
        local rc
        rc="$(cat "$exit_file")"
        printf '[INFO] Worker already exited: %s\n' "$rc"
        return "$rc"
    fi
    # 后台提交信息不等同于训练/测试成功；最终需看日志和 job.exit_code。
    printf '[INFO] SUPERVISOR_PID=%s\n[INFO] Background task submitted; inspect log/exit code for actual outcome.\n' "$supervisor_pid"
}


# 预检发生在运行目录预留之前；失败时仍保存独立日志，不假装已启动 Python。
# 启动前文件或路径校验失败时，记录失败对象类型、路径及原因；不启动模型。
report_preflight_failure() {
    local kind="$1" path="$2" reason="$3" failure_log
    # 构造统一的 FILE_LOAD_FAIL 诊断信息，便于 grep。
    local message="[ERROR] FILE_LOAD_FAIL kind=$kind path=$path stage=launcher_preflight error=$reason"
    # 向标准错误输出明确原因。
    printf '%s\n' "$message" >&2
    # 尝试创建项目日志目录及唯一失败日志，后续仍可追溯启动错误。
    if mkdir -p -- "$PROJECT_DIR/logs" &&
       failure_log="$(mktemp --suffix=.log "$PROJECT_DIR/logs/launch_failure_$(date +%Y%m%d_%H%M%S)_XXXXXX")"; then
        printf '[INFO] TIME=%s\n%s\n' "$(date '+%F %T %z')" "$message" > "$failure_log" || return 1
        printf '[INFO] FAILURE_LOG=%s\n' "$failure_log" >&2
    fi
}
