# Shared Conda path resolution and activation for install/train/test.
# Explicit paths win; never install or activate the base as the model environment.
resolve_project_conda_paths() {
    local candidate="" resolved=""
    if [[ -z "${CONDA_BASE:-}" ]]; then
        if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
            candidate="$("$CONDA_EXE" info --base 2>/dev/null)" || candidate=""
        fi
        if [[ ! -f "$candidate/etc/profile.d/conda.sh" ]] && command -v conda >/dev/null 2>&1; then
            candidate="$(conda info --base 2>/dev/null)" || candidate=""
        fi
        if [[ ! -f "$candidate/etc/profile.d/conda.sh" ]]; then
            candidate=""
            local root
            for root in "${HOME:-/nonexistent}/anaconda3" "${HOME:-/nonexistent}/miniconda3" \
                "${HOME:-/nonexistent}/miniforge3" "${HOME:-/nonexistent}/mambaforge" \
                /opt/conda /opt/anaconda3 /opt/miniconda3 /opt/miniforge3; do
                if [[ -f "$root/etc/profile.d/conda.sh" && -x "$root/bin/conda" ]]; then
                    candidate="$root"; break
                fi
            done
        fi
        CONDA_BASE="$candidate"
    fi
    [[ -n "$CONDA_BASE" && -f "$CONDA_BASE/etc/profile.d/conda.sh" && -x "$CONDA_BASE/bin/conda" ]] || {
        echo "[ERROR] Cannot locate Conda base: ${CONDA_BASE:-<not found>}; set CONDA_BASE explicitly." >&2; return 1;
    }
    CONDA_BASE="$(cd -- "$CONDA_BASE" && pwd -P)" || return 1
    ENV_NAME="${ENV_NAME:-swin_unet}"
    [[ "$ENV_NAME" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ && "$ENV_NAME" != base ]] || {
        echo "[ERROR] Invalid ENV_NAME: $ENV_NAME" >&2; return 1;
    }
    CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-$CONDA_BASE/envs/$ENV_NAME}"
    [[ "$CONDA_ENV_PREFIX" == /* ]] || { echo "[ERROR] CONDA_ENV_PREFIX must be an absolute path" >&2; return 1; }
    resolved="$(realpath -m -- "$CONDA_ENV_PREFIX")" || return 1
    [[ "$resolved" != / && "$resolved" != "$CONDA_BASE" && "$CONDA_BASE/" != "$resolved/"* ]] || {
        echo "[ERROR] Refusing base or ancestor as model environment: $resolved" >&2; return 1;
    }
    CONDA_ENV_PREFIX="$resolved"
    export CONDA_BASE CONDA_ENV_PREFIX ENV_NAME
}

activate_project_env() {
    resolve_project_conda_paths || return 1
    [[ -d "$CONDA_ENV_PREFIX/conda-meta" ]] || {
        echo "[ERROR] Missing Conda environment: $CONDA_ENV_PREFIX" >&2; return 1;
    }
    set +u
    if ! source "$CONDA_BASE/etc/profile.d/conda.sh" || ! conda activate "$CONDA_ENV_PREFIX"; then
        set -u
        echo "[ERROR] Conda activation failed" >&2
        return 1
    fi
    set -u
    export CONDA_BASE CONDA_ENV_PREFIX PYTHONNOUSERSITE=1
    [[ -x "$CONDA_ENV_PREFIX/bin/python" ]] || { echo "[ERROR] Missing environment Python" >&2; return 1; }
    PYTHON_BIN="${PYTHON_BIN:-$CONDA_ENV_PREFIX/bin/python}"
}
