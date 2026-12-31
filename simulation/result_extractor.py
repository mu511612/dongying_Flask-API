"""仿真结果概览读取辅助（离线）。

inspect_result(path) 读取一个 sim_XXXX.h5 并返回 {frames, nodes, static_features}。
"""
from data_processing.hdf5_reader import read_sample
def inspect_result(path):
    """读取 sim_XXXX.h5 并返回 {frames, nodes, static_features} 概览（当前无调用方）。"""
    d=read_sample(path); return {"frames":len(d["time_values"]),"nodes":len(d["mesh_vertices"]),"static_features":len(d["static_features"])}
