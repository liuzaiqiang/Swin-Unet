"""Count full-grid binary masks without changing the original metric policy."""
import numpy as np

def confusion_counts(pred, gt):
    p, g = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    if p.shape != g.shape:
        raise ValueError("Confusion masks must have identical shapes")
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p)) - tp
    fn = int(np.count_nonzero(g)) - tp
    return tp, int(p.size) - tp - fp - fn, fp, fn

def sum_counts(rows):
    return tuple(sum(int(row[i]) for row in rows) for i in range(4))

def format_counts(values):
    return "TP={} TN={} FP={} FN={}".format(*values)

def count_dict(values):
    return dict(zip(("TP", "TN", "FP", "FN"), values))
