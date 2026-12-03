# Shared Conda activation; source only from an executable launcher.
activate_project_env() {
    [[ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]] || {
        echo "[ERROR] Missing Conda initialization: $CONDA_BASE/etc/profile.d/conda.sh" >&2; return 1;
    }
    [[ -d "$CONDA_ENV_PREFIX/conda-meta" ]] || {
        echo "[ERROR] Missing Conda environment: $CONDA_ENV_PREFIX" >&2; return 1;
    }
    # Some Conda activation hooks reference undefined variables.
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
