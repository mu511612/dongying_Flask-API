"""LHS 抽样辅助（离线；当前 region_adapters 各自实现 build_lhs_samples，本函数暂无调用方）。

lhs(n, dimensions, seed=42) -> (n, dimensions) 单位超立方体样本。
"""
import numpy as np
from scipy.stats.qmc import LatinHypercube
def lhs(n,dimensions,seed=42):
    """返回 (n, dimensions) 的 [0,1) 拉丁超立方样本（seed=42）；当前无调用方。"""
    return LatinHypercube(d=dimensions,seed=seed).random(n)
