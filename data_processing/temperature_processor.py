"""温度场处理辅助函数：通道 1 重心插值（未被主脚本调用）。"""
import numpy as np
from .interpolation import interpolate
def process(sample,weights,indices,hydro=None):
    """取温度通道 field_sequences[:,1,:]（K），重心插值到规则网格，返回 (T, N_grid) float32。"""
    values=sample["field_sequences"][:, 1, :]
    return interpolate(values,weights,indices)
