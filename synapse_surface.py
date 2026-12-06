"""Exact cropped 3-D surface metrics for the pinned MedPy 0.5.2 protocol."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure


def surface_metrics(pred, gt, spacing=None):
    """Return HD95 and pooled ASSD; callers retain their own empty-mask policy.

    The joint foreground bounding box contains every surface voxel, including
    disconnected false positives. Zero-exterior erosion and Euclidean distances
    are translation invariant, so no resampling or approximate truncation occurs.
    """
    p, g = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    if p.ndim != 3 or p.shape != g.shape or not p.any() or not g.any():
        raise ValueError("Expected two nonempty, matching 3-D binary masks")
    roi = []
    for axis in range(p.ndim):
        other = tuple(i for i in range(p.ndim) if i != axis)
        occupied = np.flatnonzero(p.any(axis=other) | g.any(axis=other))
        roi.append(slice(int(occupied[0]), int(occupied[-1]) + 1))
    p, g = p[tuple(roi)], g[tuple(roi)]
    st = generate_binary_structure(3, 1)
    ps = p ^ binary_erosion(p, structure=st, border_value=0)
    gs = g ^ binary_erosion(g, structure=st, border_value=0)
    a = distance_transform_edt(~gs, sampling=spacing)[ps]
    b = distance_transform_edt(~ps, sampling=spacing)[gs]
    distances = np.concatenate([a, b])
    return float(np.percentile(distances, 95)), float(distances.mean())
