# -*- coding: utf-8 -*-
"""h5_to_routeA_df_velocity.py — 导出 DF 达西速度场(dl.u/v/w) 到规则网格 .mat
====================================================================
与 h5_to_routeA_velocity.py (ONE) 相同, 但针对 DF:
  - 域边界/静态维数来自 h5_to_routeA_df_mat (DF: 3251 节点, 7 维, 域 x~900m y~1800m z~2100m)
  - 样本目录 = 100 simulations DF 1.1/samples
  - n-samples 默认 40 (与 DF 温度/压力模型一致, 保证三模型 static 归一化同源)

源 H5 field_names = [p, T, dl.u, dl.v, dl.w], dl.u/v/w 为 COMSOL 达西表观渗流速度 (m/s)。
用与温度/压力相同的 Delaunay 重心插值映射到 16^3 规则网格, 输出 3 通道 .mat。

关键点:
  - VEL_CHANNELS = [2, 3, 4]   (dl.u, dl.v, dl.w)
  - 插值结构(weights/tet_idx)只算一次, 三通道复用
  - 速度无量纲背景, 无需去静水压; 直接插值
  - chunking 用 (n_spatial, n_chan, 64, 1) 大块, 避免小块(1024,1,1,1)慢读挂起

用法:
  python h5_to_routeA_df_velocity.py --n-samples 2 --out test_df_vel.mat   # 小样本验证
  python h5_to_routeA_df_velocity.py                                        # 全量 40 样本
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
    from .h5_to_routeA_mat import (
        build_grid_points, build_interp, interpolate, validate_linear,
    )
else:
    from h5_to_routeA_mat import (
        build_grid_points, build_interp, interpolate, validate_linear,
    )
if __package__:
    from .h5_to_routeA_df_mat import DOMAIN_LO, DOMAIN_HI, N_STATIC
else:
    from h5_to_routeA_df_mat import DOMAIN_LO, DOMAIN_HI, N_STATIC

VEL_CHANNELS = [2, 3, 4]          # dl.u, dl.v, dl.w
VEL_NAMES = ['dl.u', 'dl.v', 'dl.w']


def main():
    """命令行入口：解析 --samples-dir/--out/--grid/--n-samples，读取 sim_XXXX.h5 → 重心插值到 grid³ 规则网格 → 写出 HDF5(.mat)。"""
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-dir",
                    default=os.path.join(here, "转换前", "DF", "samples"))
    ap.add_argument("--out",
                    default=os.path.join(here, "转换后", "df_16x16x16_913_velocity.mat"))
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--n-samples", type=int, default=40)
    args = ap.parse_args()

    grid = args.grid
    n_spatial = grid ** 3
    n_chan = len(VEL_CHANNELS)

    first = os.path.join(args.samples_dir, "sim_0000.h5")
    if not os.path.exists(first):
        print(f"[ERROR] 找不到 {first}")
        sys.exit(1)

    # ── 参考元数据 ──
    with h5py.File(first, "r") as f:
        mesh = f["mesh_vertices"][:].astype(np.float64)
        tv = f["time_values"][:].astype(np.float64)
        sf0 = f["static_features"][:]
        n_time = int(f["field_sequences"].shape[0])
        v0 = f["field_sequences"][0, VEL_CHANNELS, :].astype(np.float64)  # (3, N_vert)
    print(f"mesh: {mesh.shape}  time steps: {n_time}  static dim: {sf0.shape[0]}")
    print(f"time range: {tv[0]:.4f} - {tv[-1]:.4f} 年")

    # ── 一次性构建插值结构 (三通道共用) ──
    grid_points = build_grid_points(grid, DOMAIN_LO, DOMAIN_HI)
    weights, tet_idx, inside = build_interp(mesh, grid_points)
    print(f"grid: {grid}^3 = {n_spatial} 点, 凸包内 {(inside).sum()}, 凸包外 {(~inside).sum()}")
    validate_linear(weights, tet_idx, inside, mesh, grid_points)

    # ── t=0 速度场量级预览 ──
    print("[预览] t=0 达西速度 (顶点网格):")
    for i, name in enumerate(VEL_NAMES):
        v = v0[i]
        print(f"  {name}: min={v.min():.4g} max={v.max():.4g} mean={v.mean():.4g} m/s")

    # ── 输出 .mat ──
    print(f"\n输出: {args.out}  ({args.n_samples} 样本, {n_chan} 通道速度场)")
    with h5py.File(args.out, "w") as fout:
        dl = fout.create_group("dl_dataset")
        dset = dl.create_dataset(
            "field_sequences",
            shape=(n_spatial, n_chan, n_time, args.n_samples),
            dtype="float32",
            chunks=(n_spatial, n_chan, 64, 1),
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
        dt = h5py.special_dtype(vlen=str)
        fn = dl.create_dataset("field_names", (n_chan, 1), dtype=dt)
        for c, name in enumerate(VEL_NAMES):
            fn[c, 0] = name

        for s in range(args.n_samples):
            pth = os.path.join(args.samples_dir, f"sim_{s:04d}.h5")
            with h5py.File(pth, "r") as f:
                sf = f["static_features"][:].astype(np.float32)
                for c, ch in enumerate(VEL_CHANNELS):
                    V = f["field_sequences"][:, ch, :].astype(np.float64)  # (913, N_vert)
                    grid_V = interpolate(V, weights, tet_idx)              # (913, N_grid)
                    dset[:, c, :, s] = grid_V.T
            dl["static_features"][:, s] = sf
            if (s + 1) % 10 == 0 or s == args.n_samples - 1:
                print(f"  样本 {s + 1}/{args.n_samples} 完成")

    print(f"[DONE] {args.out}")
    print(f"  field_sequences: ({n_spatial}, {n_chan}, {n_time}, {args.n_samples})  速度分量 m/s")


if __name__ == "__main__":
    main()
