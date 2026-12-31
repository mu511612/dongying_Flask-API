"""
h5_to_routeA_mat.py — 四面体 H5 → 16³ 规则网格 .mat 转换器（ONE 温度场；同时提供公共插值函数）
=====================================================================

将 `data_processing/转换前/ONE/samples/sim_XXXX.h5`
(非结构化四面体网格, 913步 × 5场量 × 7354节点)
转换为 training/ 训练程序可读的 HDF5(.mat) 数据集（默认 --grid 16, --n-samples 100）:

  dl_dataset/
    field_sequences  (grid³, 1, 913, 100) float32   ← 只取温度通道
    static_features  (21, 100) float32              ← T_inj + 10生产 + 10注入
    spatial_dims     [grid, grid, grid]
    time_sequences   (913, 100)                      ← 真实时间(年)
    valid_indices    (100, 1)
    field_names      'Temperature'

关键实现:
  - 温度通道索引 = 1  (field_names = [p, T, dl.u, dl.v, dl.w])
  - 100个H5共享同一套 mesh_vertices + tet_conn → Delaunay/重心坐标只算一次
  - 规则网格轴序: D=z, H=y, W=x (C-order 展平), 与 model2 的 reshape 一致
  - 凸包外网格点 → 最近邻填充(COMSOL 域非完整长方体)

用法:
  python h5_to_routeA_mat.py --n-samples 2 --out test.mat     # 小样本验证
  python h5_to_routeA_mat.py                                  # 全量 100 样本
"""

import argparse
import os
import sys

import numpy as np
import h5py
from scipy.spatial import Delaunay, cKDTree

# Windows GBK 控制台兼容: 避免非 GBK 字符(³ – ≈ 等)导致 UnicodeEncodeError
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ── ONE 1.1 实测域边界 (来自 sim_0000.h5 的 mesh_vertices min/max) ──
# x ~2.03 km, y ~1.93 km, z ~2.65 km
DOMAIN_LO = np.array([4144529.594, 647501.227, -2650.0], dtype=np.float64)
DOMAIN_HI = np.array([4146558.219, 649429.508, 0.0], dtype=np.float64)

N_STATIC = 21   # T_inj + 10生产 + 10注入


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


def interpolate(temp_vertex, weights, tet_idx):
    """temp_vertex: (T, N_vert) → (T, N_grid) 重心插值."""
    tv = temp_vertex[:, tet_idx]          # (T, N_grid, 4)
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


def main():
    """命令行入口：解析 --samples-dir/--out/--grid/--n-samples，读取 sim_XXXX.h5 → 重心插值到 grid³ 规则网格 → 写出 HDF5(.mat)。"""
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-dir",
                    default=os.path.join(here, "转换前", "ONE", "samples"))
    ap.add_argument("--out",
                    default=os.path.join(here, "转换后", "one_16x16x16_913.mat"))
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--n-samples", type=int, default=100)
    args = ap.parse_args()

    grid = args.grid
    n_spatial = grid ** 3

    first = os.path.join(args.samples_dir, "sim_0000.h5")
    if not os.path.exists(first):
        print(f"[ERROR] 找不到 {first}")
        sys.exit(1)

    # ── 读取参考元数据 (网格 / 时间 / 静态特征维度) ──
    with h5py.File(first, "r") as f:
        mesh = f["mesh_vertices"][:].astype(np.float64)
        tv = f["time_values"][:].astype(np.float64)
        sf0 = f["static_features"][:]
        n_time = int(f["field_sequences"].shape[0])
    print(f"mesh: {mesh.shape}  time steps: {n_time}  static dim: {sf0.shape[0]}")
    print(f"time range: {tv[0]:.4f} - {tv[-1]:.4f} 年 (dt~{(tv[1]-tv[0]):.5f} 年)")

    # ── 一次性构建插值结构 ──
    grid_points = build_grid_points(grid, DOMAIN_LO, DOMAIN_HI)
    weights, tet_idx, inside = build_interp(mesh, grid_points)
    print(f"grid: {grid}^3 = {n_spatial} 点, 凸包内 {(inside).sum()}, "
          f"凸包外 {(~inside).sum()}")

    err = validate_linear(weights, tet_idx, inside, mesh, grid_points)

    # ── 预分配输出 .mat ──
    print(f"输出: {args.out}  ({args.n_samples} 样本)")
    with h5py.File(args.out, "w") as fout:
        dl = fout.create_group("dl_dataset")
        dset = dl.create_dataset(
            "field_sequences",
            shape=(n_spatial, 1, n_time, args.n_samples),
            dtype="float32",
            chunks=(n_spatial // 4, 1, 1, 1),
            compression="gzip",
            compression_opts=2,
        )
        dl.create_dataset("static_features", shape=(N_STATIC, args.n_samples),
                          dtype="float32")
        dl.create_dataset("spatial_dims",
                          data=np.array([[grid], [grid], [grid]], dtype=np.float64))
        dl.create_dataset("time_sequences",
                          data=np.tile(tv[:, None], (1, args.n_samples)).astype(np.float64))
        dl.create_dataset("valid_indices",
                          data=np.ones((args.n_samples, 1), dtype=np.float64))
        dt = h5py.string_dtype()
        fn = dl.create_dataset("field_names", (1, 1), dtype=dt)
        fn[0, 0] = "Temperature"

        # ── 逐样本处理 ──
        for s in range(args.n_samples):
            p = os.path.join(args.samples_dir, f"sim_{s:04d}.h5")
            with h5py.File(p, "r") as f:
                T = f["field_sequences"][:, 1, :].astype(np.float64)   # (913, N_vert)
                sf = f["static_features"][:].astype(np.float32)
            grid_T = interpolate(T, weights, tet_idx)                   # (913, N_grid)
            dset[:, 0, :, s] = grid_T.T
            dl["static_features"][:, s] = sf
            if (s + 1) % 10 == 0 or s == args.n_samples - 1:
                print(f"  样本 {s + 1}/{args.n_samples} 完成")

    print(f"[DONE] {args.out}")
    print(f"  field_sequences: ({n_spatial}, 1, {n_time}, {args.n_samples})")


if __name__ == "__main__":
    main()
