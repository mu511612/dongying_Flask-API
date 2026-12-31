"""h5_to_routeA_pressure.py — 导出压力注采压差场 到规则网格 .mat
================================================================
压力场 = 静水压背景(p_hydro, 只随深度 z) + 注采压差(井旁, 由21维参数决定)。

EDA 已确认:
  - p(t=0) 与 z 相关系数 -0.997 → 静水压主导
  - 压力是准稳态(漂移 ~kPa vs 压差 ~MPa), 注采压差在 t=0 就已建立
  - p(0) 跨样本差 49 MPa → 不能以 p(0) 为基线(它已含注采压差)

因此目标 = 注采压差场 = p(t) - p_hydro(z), 其中 p_hydro(z) 由 p(0) 对 z 线性拟合得到。

导出全时序压差场; 训练时再取稳态帧(中位数)作为标签。

用法:
  python h5_to_routeA_pressure.py --n-samples 2 --out test_p.mat
  python h5_to_routeA_pressure.py
"""
import argparse
import os
import sys

import numpy as np
import h5py

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(__file__))
if __package__:
    from .h5_to_routeA_mat import (
        build_grid_points, build_interp, interpolate, validate_linear,
        DOMAIN_LO, DOMAIN_HI, N_STATIC,
    )
else:
    from h5_to_routeA_mat import (
        build_grid_points, build_interp, interpolate, validate_linear,
        DOMAIN_LO, DOMAIN_HI, N_STATIC,
    )

P_CHANNEL = 0  # field_names = [p, T, dl.u, dl.v, dl.w]


def fit_hydrostatic(mesh, p0):
    """对 p0 做 z 线性拟合, 返回 (a, b) 使 p_hydro = a*z + b."""
    z = mesh[:, 2]
    A = np.stack([z, np.ones_like(z)], axis=1)
    coef, *_ = np.linalg.lstsq(A, p0, rcond=None)
    return float(coef[0]), float(coef[1])


def main():
    """命令行入口：解析 --samples-dir/--out/--grid/--n-samples，读取 sim_XXXX.h5 → 重心插值到 grid³ 规则网格 → 写出 HDF5(.mat)。"""
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-dir",
                    default=os.path.join(here, "转换前", "ONE", "samples"))
    ap.add_argument("--out",
                    default=os.path.join(here, "转换后", "one_16x16x16_913_pressure.mat"))
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--n-samples", type=int, default=100)
    args = ap.parse_args()

    grid = args.grid
    n_spatial = grid ** 3

    first = os.path.join(args.samples_dir, "sim_0000.h5")
    if not os.path.exists(first):
        print(f"[ERROR] 找不到 {first}")
        sys.exit(1)

    with h5py.File(first, "r") as f:
        mesh = f["mesh_vertices"][:].astype(np.float64)
        tv = f["time_values"][:].astype(np.float64)
        sf0 = f["static_features"][:]
        n_time = int(f["field_sequences"].shape[0])
        p0_vert = f["field_sequences"][0, P_CHANNEL, :].astype(np.float64)
    print(f"mesh: {mesh.shape}  time steps: {n_time}  static dim: {sf0.shape[0]}")

    grid_points = build_grid_points(grid, DOMAIN_LO, DOMAIN_HI)
    weights, tet_idx, inside = build_interp(mesh, grid_points)
    print(f"grid: {grid}^3 = {n_spatial} 点, 凸包内 {(inside).sum()}, 凸包外 {(~inside).sum()}")
    validate_linear(weights, tet_idx, inside, mesh, grid_points)

    # ── 静水压拟合 (sample 0 的 p0, 顶点网格) ──
    a, b = fit_hydrostatic(mesh, p0_vert)
    print(f"\n[静水压拟合] p_hydro = {a:.4g}*z + {b:.4g}  梯度 {a/1e3:.2f} kPa/m "
          f"(纯水 ~9.8 kPa/m)")
    z_grid = grid_points[:, 2]
    p_hydro_grid = a * z_grid + b   # (N_grid,) 16³ 网格上的静水压

    # ── 验证: 去静水压后, t=0 的残差应为井旁注采压差 ──
    grid_p0 = interpolate(p0_vert[None, :], weights, tet_idx)[0]
    resid0 = grid_p0 - p_hydro_grid
    print(f"[验证] t=0 压差场(去静水压后): std={resid0.std():.4g} Pa  "
          f"[min,max]=[{resid0.min():.4g},{resid0.max():.4g}] Pa")
    print(f"       (std 应在 ~0.1-0.6 MPa 量级, 即井旁注采压差)")

    print(f"\n输出: {args.out}  ({args.n_samples} 样本, 目标=注采压差场)")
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
        dl.create_dataset("static_features", shape=(N_STATIC, args.n_samples), dtype="float32")
        dl.create_dataset("spatial_dims",
                          data=np.array([[grid], [grid], [grid]], dtype=np.float64))
        dl.create_dataset("time_sequences",
                          data=np.tile(tv[:, None], (1, args.n_samples)).astype(np.float64))
        dl.create_dataset("valid_indices",
                          data=np.ones((args.n_samples, 1), dtype=np.float64))
        dt = h5py.string_dtype()
        fn = dl.create_dataset("field_names", (1, 1), dtype=dt)
        fn[0, 0] = "Pressure_drawdown"

        for s in range(args.n_samples):
            pth = os.path.join(args.samples_dir, f"sim_{s:04d}.h5")
            with h5py.File(pth, "r") as f:
                p = f["field_sequences"][:, P_CHANNEL, :].astype(np.float64)  # (913, N_vert)
                sf = f["static_features"][:].astype(np.float32)
            grid_p = interpolate(p, weights, tet_idx)          # (913, N_grid)
            grid_dd = grid_p - p_hydro_grid[None, :]           # 注采压差场 (去静水压)
            dset[:, 0, :, s] = grid_dd.T
            dl["static_features"][:, s] = sf
            if (s + 1) % 10 == 0 or s == args.n_samples - 1:
                print(f"  样本 {s + 1}/{args.n_samples} 完成")

    print(f"[DONE] {args.out}")
    print(f"  field_sequences: ({n_spatial}, 1, {n_time}, {args.n_samples})  目标=注采压差场 (Pa)")


if __name__ == "__main__":
    main()
