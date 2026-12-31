"""速度场处理辅助函数：通道 2:5 三分量插值（未被主脚本调用）。"""
import numpy as np
from .interpolation import interpolate
def process(sample,weights,indices,hydro=None):
    """取速度通道 field_sequences[:,2:5,:]（dl.u/v/w，m/s），逐通道插值并堆叠返回 (T, 3, N_grid)。"""
    values=sample["field_sequences"][:, 2:5, :]
    return np.stack([interpolate(values[:,i,:],weights,indices) for i in range(3)],axis=1)
