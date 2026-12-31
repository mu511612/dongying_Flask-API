"""重心插值/线性校验辅助函数（当前未被主脚本调用；主脚本 h5_to_routeA_mat.py 内含同名实现）。

- interpolate(field_vertex, weights, tet_idx): 任意场量 (T, N_vert) → (T, N_grid) 重心插值
- validate_linear(...): 用线性函数检验凸包内插值精度
"""
import numpy as np
def interpolate(field_vertex, weights, tet_idx):
    """field_vertex: (T, N_vert) → (T, N_grid) 重心插值."""
    tv = field_vertex[:, tet_idx]          # (T, N_grid, 4)
    return (tv * weights).sum(axis=2).astype(np.float32)   # (T, N_grid)


def validate_linear(weights, tet_idx, inside, mesh_vertices, grid_points):
    """验证插值: 线性函数应被精确复现(凸包内)."""
    a = np.array([1.0, -2.0, 3.0], dtype=np.float64)
    f_vert = mesh_vertices @ a + 5.0
    f_grid_true = grid_points @ a + 5.0
    f_grid_interp = interpolate(f_vert[None, :], weights, tet_idx)[0]
    err = np.abs(f_grid_interp - f_grid_true)
    n_out = int((~inside).sum())
    print(f"  [验证] 线性函数插值: 凸包内 max err = {err[inside].max():.2e}, "
          f"凸包外点数 = {n_out} (最近邻填充)")
    return float(err[inside].max())


