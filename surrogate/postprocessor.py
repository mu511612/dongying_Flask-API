"""推理后处理：把三通道达西速度场归一化为单位方向向量。"""
import numpy as np


def velocity_direction(v_field):
    """(3,D,H,W) 速度 m/s → 单位方向向量（模=1，仅表流向；|v| ≤ 1e-12 处保持 [0,0,0]）。"""
    mag = np.sqrt(np.sum(v_field.astype(np.float64) ** 2, axis=0))  # (D,H,W)
    eps = 1e-12
    scale = np.where(mag > eps, mag, 1.0)   # 近零速度保持 [0,0,0], 避免除零
    return (v_field / scale[None]).astype(np.float32)
