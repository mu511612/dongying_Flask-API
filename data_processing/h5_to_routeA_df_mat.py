"""h5_to_routeA_df_mat.py — DF(四面体 H5) → 规则网格 .mat 转换器 (温度场)
=====================================================================
将 `100 simulations DF 1.1/samples/sim_XXXX.h5`
(非结构化四面体网格, 913步 × 5场量 × 3251节点)
转换为 training/ 训练程序可读的 HDF5(.mat) 数据集:

  dl_dataset/
    field_sequences  (grid^3, 1, 913, 40) float32   ← 只取温度通道(idx=1)
    static_features  (7, 40) float32                ← T_inj + 6口泵井
    spatial_dims     [grid, grid, grid]
    time_sequences   (913, 40)
    valid_indices    (40, 1)
    field_names      'Temperature'

DF 与 ONE 的差异:
  - DF: 3251 节点 / 7 维静态特征 / 域 x~900m y~1800m z~2100m
  - ONE: 7354 节点 / 21 维静态特征 / 域 x~2.03km y~1.93km z~2.65km
  - 温度通道索引一致 = 1 (field_names = [p, T, dl.u, dl.v, dl.w])

用法:
  python h5_to_routeA_df_mat.py --n-samples 2 --out test_df.mat   # 小样本验证
  python h5_to_routeA_df_mat.py                                   # 前 40 样本
"""
import argparse
import os
import sys

import numpy as np
import h5py

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if __package__:
    from .h5_to_routeA_mat import build_grid_points, build_interp, interpolate, validate_linear
else:
    from h5_to_routeA_mat import build_grid_points, build_interp, interpolate, validate_linear

# ── DF 1.1 实测域边界 (sim_0000.h5 mesh_vertices min/max) ──
# x 4151600→4152500 (900m), y 643000→644800 (1800m), z -2100→0 (2100m)
DOMAIN_LO = np.array([4151600.0, 643000.0, -2100.0], dtype=np.float64)
DOMAIN_HI = np.array([4152500.0, 644800.0, 0.0], dtype=np.float64)

N_STATIC = 7   # T_inj + pump_XDC1/XDC3/XDC4/XDG1/XDG3/XDG4
TEMP_CHANNEL = 1  # field_names = [p, T, dl.u, dl.v, dl.w]


def main():
    """命令行入口：解析 --samples-dir/--out/--grid/--n-samples，读取 sim_XXXX.h5 → 重心插值到 grid³ 规则网格 → 写出 HDF5(.mat)。"""
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-dir",
                    default=os.path.join(here, "转换前", "DF", "samples"))
    ap.add_argument("--out",
                    default=os.path.join(here, "转换后", "df_16x16x16_913.mat"))
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--n-samples", type=int, default=40)
    args = ap.parse_args()

    grid = args.grid
    n_spatial = grid ** 3

    first = os.path.join(args.samples_dir, "sim_0000.h5")
    if not os.path.exists(first):
        print(f"[ERROR] 找不到 {first}")
        sys.exit(1)

    # ── 读取参考元数据 ──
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

        for s in range(args.n_samples):
            p = os.path.join(args.samples_dir, f"sim_{s:04d}.h5")
            with h5py.File(p, "r") as f:
                T = f["field_sequences"][:, TEMP_CHANNEL, :].astype(np.float64)  # (913, N_vert)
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
