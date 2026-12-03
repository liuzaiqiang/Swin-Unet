"""Read-only file load diagnostics. Success is reported once per kind/path/run."""
import logging
import os
import sys
from contextlib import contextmanager

_seen = set()
_early = []


def _emit(level, message):
    logger = logging.getLogger()
    if logger.handlers:
        logger.log(level, message)
    else:
        # Config loading precedes the run log; nohup captures this immediately.
        print(message, file=sys.stderr if level >= logging.WARNING else sys.stdout, flush=True)
        _early.append((level, message))


def replay_early_to_file():
    """Copy early events to the newly opened per-run file only, not stdout twice."""
    logger = logging.getLogger()
    for level, message in _early:
        record = logger.makeRecord(logger.name, level, __file__, 0, message, (), None)
        for handler in logger.handlers:
            if isinstance(handler, logging.FileHandler) and level >= handler.level:
                handler.handle(record)
    _early.clear()


def load_ok(kind, path, detail=""):
    path = os.path.abspath(os.fspath(path))
    key = (kind, path)
    if key not in _seen:
        _seen.add(key)
        _emit(logging.INFO, f"FILE_LOAD_OK kind={kind} path={path} {detail}".rstrip())


def load_warning(kind, path, detail):
    _emit(logging.WARNING, f"FILE_LOAD_WARNING kind={kind} path={os.path.abspath(os.fspath(path))} {detail}")


@contextmanager
def file_load(kind, path, *, report_success=True):
    """Log failure with the exact path, re-raise unchanged; success only after the block."""
    try:
        yield
    except Exception as exc:
        _emit(logging.ERROR, f"FILE_LOAD_FAIL kind={kind} path={os.path.abspath(os.fspath(path))} "
                             f"error={type(exc).__name__}: {exc}")
        raise
    else:
        if report_success:
            load_ok(kind, path)


def log_batch_files(batch, split):
    # Called in the main process after DataLoader delivers validated samples.
    # This deduplicates across workers, epochs, and the two TopN evaluation passes.
    for path in batch["source_path"]:
        load_ok("synapse_" + split, path, "image_and_label_read_and_validated=true")
