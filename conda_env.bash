# Shared Conda path resolution and activation for install/train/test.
# Explicit paths win; never install or activate the base as the model environment.
# 解析 Conda 主目录与模型环境路径的共享函数。显式设置优先，其次尝试当前 Conda 命令，最后探测常见安装位置；训练、测试和安装都调用相同逻辑。
resolve_project_conda_paths() {
    # 局部变量存放候选路径与规范化结果。
    local candidate="" resolved=""
    # 仅在未提供 CONDA_BASE 时自动查找，避免覆盖用户明确选择。
    if [[ -z "${CONDA_BASE:-}" ]]; then
        # 优先通过 CONDA_EXE 指向的可执行文件定位当前 Conda 主目录。
        if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
            # info --base 获取真实主目录；失败时将候选置空继续探测。
            candidate="$("$CONDA_EXE" info --base 2>/dev/null)" || candidate=""
        fi
        # 若候选不合法且 PATH 中存在 conda，再用该命令尝试。
        if [[ ! -f "$candidate/etc/profile.d/conda.sh" ]] && command -v conda >/dev/null 2>&1; then
            candidate="$(conda info --base 2>/dev/null)" || candidate=""
        fi
        # 自动发现失败时遍历用户目录与 /opt 下常见安装位置。
        if [[ ! -f "$candidate/etc/profile.d/conda.sh" ]]; then
            candidate=""
            local root
            # 候选目录列表的命令有反斜杠续行，不能在续行内部插入注释。
            for root in "${HOME:-/nonexistent}/anaconda3" "${HOME:-/nonexistent}/miniconda3" \
                "${HOME:-/nonexistent}/miniforge3" "${HOME:-/nonexistent}/mambaforge" \
                /opt/conda /opt/anaconda3 /opt/miniconda3 /opt/miniforge3; do
                # 要求目录同时有 conda.sh 和可执行 Conda 程序。
                if [[ -f "$root/etc/profile.d/conda.sh" && -x "$root/bin/conda" ]]; then
                    # 找到第一项有效候选即结束循环。
                    candidate="$root"; break
                fi
            done
        fi
        # 将发现的路径用于 CONDA_BASE。
        CONDA_BASE="$candidate"
    fi
    # 最终检查主目录必要文件；无效则给出可显式配置的提示。
    [[ -n "$CONDA_BASE" && -f "$CONDA_BASE/etc/profile.d/conda.sh" && -x "$CONDA_BASE/bin/conda" ]] || {
        echo "[ERROR] Cannot locate Conda base: ${CONDA_BASE:-<not found>}; set CONDA_BASE explicitly." >&2; return 1;
    }
    # 规范化 Conda 主目录物理路径，减少符号链接造成的比较差异。
    CONDA_BASE="$(cd -- "$CONDA_BASE" && pwd -P)" || return 1
    # 选择默认模型环境名。
    ENV_NAME="${ENV_NAME:-swin_unet}"
    # 限制环境名称为安全字符且不允许 base，防止污染主环境。
    [[ "$ENV_NAME" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ && "$ENV_NAME" != base ]] || {
        echo "[ERROR] Invalid ENV_NAME: $ENV_NAME" >&2; return 1;
    }
    # 若未指定 prefix，则根据主目录和环境名推导；显式值优先。
    CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-$CONDA_BASE/envs/$ENV_NAME}"
    # 要求模型环境绝对路径，以便不同工作目录下使用。
    [[ "$CONDA_ENV_PREFIX" == /* ]] || { echo "[ERROR] CONDA_ENV_PREFIX must be an absolute path" >&2; return 1; }
    # realpath -m 规范化即使尚未创建的目标路径。
    resolved="$(realpath -m -- "$CONDA_ENV_PREFIX")" || return 1
    # 拒绝将根目录、Conda 主目录或其祖先当作模型环境。
    [[ "$resolved" != / && "$resolved" != "$CONDA_BASE" && "$CONDA_BASE/" != "$resolved/"* ]] || {
        echo "[ERROR] Refusing base or ancestor as model environment: $resolved" >&2; return 1;
    }
    # 保存规范化后的目标环境路径。
    CONDA_ENV_PREFIX="$resolved"
    # 导出给 Python、训练及测试子进程。
    export CONDA_BASE CONDA_ENV_PREFIX ENV_NAME
}

# 激活已经安装的模型环境，不在运行训练时自动安装依赖。
activate_project_env() {
    # 先解析并验证路径。
    resolve_project_conda_paths || return 1
    # 检查 conda-meta，确认目标确实是 Conda 环境。
    [[ -d "$CONDA_ENV_PREFIX/conda-meta" ]] || {
        echo "[ERROR] Missing Conda environment: $CONDA_ENV_PREFIX" >&2; return 1;
    }
    # 暂时关闭 nounset，以兼容 Conda 初始化中的环境变量处理。
    set +u
    # 先 source conda.sh 再 activate 指定绝对路径，两者失败均终止。
    if ! source "$CONDA_BASE/etc/profile.d/conda.sh" || ! conda activate "$CONDA_ENV_PREFIX"; then
        set -u
        echo "[ERROR] Conda activation failed" >&2
        return 1
    fi
    # 恢复严格未定义变量检查。
    set -u
    # 向子进程传递环境路径并禁止使用用户级Python包。
    export CONDA_BASE CONDA_ENV_PREFIX PYTHONNOUSERSITE=1
    # 确认实际环境内 Python 可执行。
    [[ -x "$CONDA_ENV_PREFIX/bin/python" ]] || { echo "[ERROR] Missing environment Python" >&2; return 1; }
    # 使用目标环境解释器，除非调用者明确设置 PYTHON_BIN。
    PYTHON_BIN="${PYTHON_BIN:-$CONDA_ENV_PREFIX/bin/python}"
}
