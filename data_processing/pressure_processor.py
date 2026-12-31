"""压力场处理辅助函数：去静水压 + 重心插值（未被主脚本调用）。"""
import numpy as np
from .interpolation import interpolate
def process(sample,weights,indices,hydro=None):
    """取压力通道 field_sequences[:,0,:]（Pa），按 hydro=(a,b) 或对 t=0 最小二乘拟合扣除静水压 a*z+b 得 Δp (Pa)，再插值返回 (T, N_grid)。"""
    values=sample["field_sequences"][:, 0, :]
    z=sample["mesh_vertices"][:,2]
    a,b=hydro if hydro is not None else np.linalg.lstsq(np.stack([z,np.ones_like(z)],axis=1),sample["field_sequences"][0,0],rcond=None)[0]
    values=values-(a*z+b)
    return interpolate(values,weights,indices)
