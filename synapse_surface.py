"""Exact cropped 3-D surface metrics for the pinned MedPy 0.5.2 protocol."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure


# HD95 与 ASSD 的 CPU 优化实现。对预测和真值取共同前景包围盒，只裁掉两者都为背景的外部区域；包围盒包含所有前景体素，包括离群假阳性。二值腐蚀用外部0边界，表面提取和欧氏距离在平移下保持不变，因此该裁剪不改变
# 双向表面距离数组。对两个方向分别执行距离变换并采样后，拼接计算95百分位与整体均值（pooled ASSD）。它与分别求两个方向均值再取平均的 ASSD 定义不同，尤其当表面点数不同时；当前沿用 MedPy 0.5.2 
# 口径。空掩膜由调用者按原规则处理，不在此处伪造距离。
def surface_metrics(pred, gt, spacing=None):
    """Return HD95 and pooled ASSD; callers retain their own empty-mask policy.

    The joint foreground bounding box contains every surface voxel, including
    disconnected false positives. Zero-exterior erosion and Euclidean distances
    are translation invariant, so no resampling or approximate truncation occurs.
    """
    # 转换成 bool，确保后续 ~ 和 ^ 是二值取反与异或。
    p, g = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    # 要求同形状非空3D掩膜，错误输入立即报错。
    if p.ndim != 3 or p.shape != g.shape or not p.any() or not g.any():
        raise ValueError("Expected two nonempty, matching 3-D binary masks")
    roi = []
    # 分别在三个空间轴上寻找前景最小/最大坐标。
    for axis in range(p.ndim):
        # 构造除当前轴外的其他维度，用于投影。
        other = tuple(i for i in range(p.ndim) if i != axis)
        # 对两份掩膜分别沿其他轴做 any，并取并集，找出该轴所有占用位置。
        occupied = np.flatnonzero(p.any(axis=other) | g.any(axis=other))
        # slice 的终点不包含，因此最大前景索引加1。
        roi.append(slice(int(occupied[0]), int(occupied[-1]) + 1))
    # 使用相同包围盒同时裁剪预测和真值；没有对数据重采样。
    p, g = p[tuple(roi)], g[tuple(roi)]
    # 构造3D一阶连通结构，即中心及6个面邻接体素。
    st = generate_binary_structure(3, 1)
    # 预测前景与其腐蚀结果做异或，提取单体素厚表面。
    ps = p ^ binary_erosion(p, structure=st, border_value=0)
    # 真值采用同样的表面提取方法。
    gs = g ^ binary_erosion(g, structure=st, border_value=0)
    # 对真值表面取反并执行 EDT，在预测表面位置采样得到预测→真值最近表面距离。
    a = distance_transform_edt(~gs, sampling=spacing)[ps]
    # 对预测表面做同类计算，在真值表面采样得到反方向距离。
    b = distance_transform_edt(~ps, sampling=spacing)[gs]
    # 拼接不同长度的方向距离数组，避免把它们错误构造成规则二维数组。
    distances = np.concatenate([a, b])
    # 从拼接数组计算95百分位和算术平均；spacing=None 表示网格距离，不自动推断物理毫米。
    return float(np.percentile(distances, 95)), float(distances.mean())
