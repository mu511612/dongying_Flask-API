"""规则网格生成与 Delaunay 重心插值权重构建（辅助模块，未被主脚本调用；主脚本 h5_to_routeA_mat.py 内含同名实现）。"""
import numpy as np
from scipy.spatial import Delaunay,cKDTree
def build_grid_points(grid, lo, hi):
    """生成 (D=z, H=y, W=x) 规则网格点, 返回 (N, 3) 按 x,y,z 顺序."""
    D = H = W = grid
    zv = np.linspace(lo[2], hi[2], D)   # z
    yv = np.linspace(lo[1], hi[1], H)   # y
    xv = np.linspace(lo[0], hi[0], W)   # x
    Z, Y, X = np.meshgrid(zv, yv, xv, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)  # (N,3) 顺序 x,y,z
    return pts


def build_interp(mesh_vertices, grid_points):
    """
    一次性构建插值结构:
      返回 (weights, tet_idx, inside)
      - weights : (N_grid, 4) 重心权重 (凸包外点为 [1,0,0,0] 最近邻)
      - tet_idx : (N_grid, 4) 对应四面体的4个顶点索引
      - inside  : (N_grid,) bool 是否在凸包内
    """
    # 平移居中, 提高 Delaunay 数值稳定性 (重心坐标对平移不变)
    center = mesh_vertices.mean(axis=0)
    vc = mesh_vertices - center
    gc = grid_points - center

    tri = Delaunay(vc)
    simplex = tri.find_simplex(gc)

    # 最近邻 (用于凸包外点填充)
    tree = cKDTree(mesh_vertices)
    _, nn = tree.query(grid_points)

    n = grid_points.shape[0]
    weights = np.zeros((n, 4), dtype=np.float64)
    tet_idx = np.zeros((n, 4), dtype=np.int64)
    tet_idx[:, 0] = nn
    weights[:, 0] = 1.0

    inside = simplex >= 0
    if inside.any():
        s = simplex[inside]
        verts = tri.simplices[s]          # (m, 4) 顶点索引
        v = mesh_vertices[verts]          # (m, 4, 3)
        v0 = v[:, 0, :]                   # (m, 3)
        e1 = v[:, 1, :] - v0
        e2 = v[:, 2, :] - v0
        e3 = v[:, 3, :] - v0
        A = np.stack([e1, e2, e3], axis=2)          # (m,3,3) 列=边向量
        rhs = (grid_points[inside] - v0)[:, :, None]  # (m,3,1)
        w123 = np.linalg.solve(A, rhs)[:, :, 0]      # (m,3) = [w1,w2,w3]
        w0 = 1.0 - w123.sum(axis=1)
        weights[inside, 0] = w0
        weights[inside, 1:] = w123
        tet_idx[inside] = verts

    return weights, tet_idx, inside


