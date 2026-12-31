"""读取 sim_XXXX.h5 样本并校验形状的辅助函数。"""
import h5py
import numpy as np
def read_sample(path):
    """读取 sim_XXXX.h5 的 mesh_vertices / field_sequences / static_features / time_values，并校验 field_sequences 形状 == (T, 5, N_v)，不符抛 ValueError。"""
    with h5py.File(path,"r") as f:
        result={k:f[k][:] for k in ("mesh_vertices","field_sequences","static_features","time_values")}
    if result["field_sequences"].shape != (len(result["time_values"]),5,len(result["mesh_vertices"])): raise ValueError("invalid sample shape")
    return result
