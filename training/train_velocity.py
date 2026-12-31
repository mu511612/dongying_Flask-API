"""train_velocity.py — 达西速度场 (u,v,w 三分量) MAML 代理模型 (CNN+LSTM)
==========================================================================
复用温度/压力场的 CNN encoder + LSTM + CNN decoder 架构, 输入 10 帧历史
速度三分量场 + 21维注采参数 → 预测下一帧速度三分量场, 自回归 rollout 逐帧。

与压力场的差异:
  - 数据 = 达西速度三分量 dl.u/dl.v/dl.w (m/s), 3 通道输入 + 3 通道输出
  - 归一化 = 符号保留 sqrt + MinMax (速度有正负方向 + 井旁长尾)
  - 输入历史帧也归一化 (速度量纲 ~1e-5..1e-8 m/s, 需归一化数值稳定)
  - n_input_channels=3 / n_output_channels=3 (TemperatureModel 已支持)

用法:
  python train_velocity.py --epochs 200
"""
import os, sys, glob, json, warnings
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import h5py
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(__file__))
from model2 import TemperatureModel, MAMLConfig, compute_metrics
from train_pressure import (PressureConfig,
                            PressureDataProcessor, PressureMAML_Trainer)

warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────────────────
class VelocityScaler:
    """符号保留 sqrt + MinMax (m/s ↔ [0,1]), 内存友好.

    逐样本 fit/transform 避免全量 sign-sqrt 的 ~20GB 峰值.
    内部仍用 sklearn MinMaxScaler (checkpoint 序列化兼容 .mm 属性).
    """

    def __init__(self):
        """初始化 MinMaxScaler(feature_range=(0,1))。"""
        self.mm = MinMaxScaler(feature_range=(0, 1))

    def fit(self, x_phys):
        """逐样本在 sign(x)*sqrt(|x|) 空间统计全局 min/max 并拟合 MinMaxScaler（避免全量峰值内存）。"""
        s_min, s_max = np.inf, -np.inf
        for i in range(x_phys.shape[0]):
            s = np.sign(x_phys[i]) * np.sqrt(np.abs(x_phys[i]))
            s_min = min(s_min, float(s.min()))
            s_max = max(s_max, float(s.max()))
        # 用两个极值拟合 MinMaxScaler (内存轻量), 保证 transform 精确覆盖 [0,1]
        self.mm.fit(np.array([[s_min], [s_max]], dtype=np.float64))
        return self

    def transform(self, x_phys):
        """物理速度 (m/s) → 归一化 [0,1]（符号保留 sqrt 后 MinMax）。"""
        s = np.sign(x_phys) * np.sqrt(np.abs(x_phys))
        return self.mm.transform(s.reshape(-1, 1)).reshape(x_phys.shape).astype(np.float32)

    def inverse_transform(self, x_norm):
        """归一化值 → 物理速度 (m/s)（sign(s)*s² 逆变换）。"""
        s = self.mm.inverse_transform(x_norm.reshape(-1, 1)).reshape(x_norm.shape)
        return (np.sign(s) * (s ** 2)).astype(np.float32)


# ──────────────────────────────────────────────────────────
class VelocityConfig(PressureConfig):
    """速度三分量训练配置：数据文件/权重与结果目录、n_input_channels=n_output_channels=3、滑窗与 MAML 超参数。"""
    def __init__(self):
        """在 MAMLConfig 默认值上覆盖速度专用配置：data_file='one_16x16x16_913_velocity.mat'、model_dir/results_dir、三通道输入/输出与滑窗参数。"""
        super().__init__()
        self.data_file = 'one_16x16x16_913_velocity.mat'
        self.model_dir = 'maml_models_velocity_film'          # 速度模型检查点目录
        self.results_dir = 'final_results_velocity_film'      # 速度评估结果目录
        self.n_input_channels = 3    # dl.u / dl.v / dl.w 三分量
        self.n_output_channels = 3
        self.sequence_length = 10
        self.window_stride = 5
        self.max_windows = 5000
        self.num_tasks = 5000
        self.meta_batch_size = 4
        self.num_meta_epochs = 200


# ──────────────────────────────────────────────────────────
class VelocityDataProcessor(PressureDataProcessor):
    """读达西速度三分量场 + 3 通道归一化 + 3 通道 X/y."""

    def load(self, test_split=0.3, n_bins=5):
        """读取速度 .mat（4096×3×913×100，m/s），计算 |v| 时间 std 的跨样本敏感度权重；三通道共用 sqrt+MinMax 变换，构建 10 帧滑窗与条件任务并划分 train/test。"""
        path = os.path.join(self.config.data_root.strip(), self.config.data_file.strip())
        with h5py.File(path, 'r') as f:
            dl = f['dl_dataset']
            static = dl['static_features'][:].T.astype(np.float32)   # (100, 21)
            field = np.asarray(dl['field_sequences'][:, :, :, :], dtype=np.float32)  # (4096, 3, 913, 100) 已是 float32, 无复制
            dims = dl['spatial_dims'][:].flatten().astype(int)
        D, H, W = int(dims[0]), int(dims[1]), int(dims[2])
        self.config.spatial_dims = (D, H, W)
        C = field.shape[1]
        n = static.shape[0]
        T_total = field.shape[2]

        # 逐帧速度三分量场 (n, T, C, D, H, W)
        field = field.reshape(D, H, W, C, T_total, n).transpose(5, 4, 3, 0, 1, 2)
        print(f"Grid: {D}x{H}x{W}, 通道: {C}, 时间步: {T_total}, 样本: {n}", flush=True)
        # 速度模长诊断 (仅样本0, 内存友好)
        m0 = np.sqrt(np.sum(field[0].astype(np.float64) ** 2, axis=1))  # (T, D, H, W)
        print(f"速度模长 |v| (样本0): 范围 [{m0.min():.3g}, {m0.max():.3g}] m/s, "
              f"p99={np.percentile(m0, 99):.3g} m/s", flush=True)

        # ── 参数敏感度加权: 逐样本计算 |v| 时间振幅 → 跨样本敏感度 ──
        if self.config.use_loss_weight:
            amp = np.empty((n, D, H, W), dtype=np.float32)
            for i in range(n):
                mi = np.sqrt(np.sum(field[i].astype(np.float64) ** 2, axis=1))  # (T, D, H, W)
                amp[i] = mi.std(axis=0).astype(np.float32)                     # (D, H, W)
            sens = amp.std(axis=0)                                             # (D, H, W) 跨样本敏感度
            baseline = float(np.median(sens)) + 1e-6
            w = (sens + baseline).astype(np.float32)
            w = w / w.mean()
            self.loss_weight = w
            print(f"[loss-weight] 敏感度范围 [{sens.min():.4f}, {sens.max():.4f}], "
                  f"权重范围 [{w.min():.4f}, {w.max():.4f}] (均值1)", flush=True)
            del amp, sens
        else:
            self.loss_weight = None

        # 符号保留 sqrt + MinMax (输入帧与目标共用同一 scaler, 逐样本内存友好)
        self.target_scaler = VelocityScaler().fit(field)
        for i in range(field.shape[0]):
            field[i] = self.target_scaler.transform(field[i])
        print(f"归一化速度场: 范围 [{field.min():.4f}, {field.max():.4f}]", flush=True)

        seq = self.config.sequence_length
        stride = self.config.window_stride

        # 滑动窗口
        pairs = []
        for s in range(n):
            for t in range(0, T_total - seq, stride):
                pairs.append((s, t))
        pairs = np.array(pairs, dtype=np.int64)
        if len(pairs) > self.config.max_windows:
            rng = np.random.default_rng(self.config.random_seed)
            sel = rng.choice(len(pairs), self.config.max_windows, replace=False)
            pairs = pairs[sel]
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
        nw = len(pairs)
        print(f"滑动窗口: {nw} 个 (stride={stride}, seq={seq})", flush=True)

        X = np.empty((nw, seq, C, D, H, W), dtype=np.float32)
        y = np.empty((nw, C, D, H, W), dtype=np.float32)
        s_win = np.empty((nw, static.shape[1]), dtype=np.float32)
        t_win = np.empty((nw, seq), dtype=np.int64)
        for i in range(nw):
            s, t = int(pairs[i, 0]), int(pairs[i, 1])
            X[i] = field[s, t:t + seq]
            y[i] = field[s, t + seq]
            s_win[i] = static[s]
            t_win[i] = np.arange(t, t + seq)
        static = s_win
        del field

        # 分箱 (T_inj × 总流量) —— 与压力场一致
        inj_temp = static[:, 0].copy()
        rate_end = 11 if self.config.n_static_features == 21 else self.config.n_static_features
        inj_rate = static[:, 1:rate_end].sum(axis=1)
        temp_bins = np.linspace(inj_temp.min(), inj_temp.max(), n_bins + 1)
        rate_bins = np.linspace(inj_rate.min(), inj_rate.max(), n_bins + 1)
        temp_bins[-1] += 1e-6; rate_bins[-1] += 1e-6
        group_ids = (np.digitize(inj_temp, temp_bins) - 1) * n_bins + \
                    (np.digitize(inj_rate, rate_bins) - 1)
        print(f"Bins (n_bins={n_bins}): {len(np.unique(group_ids))} groups", flush=True)

        self.static_scaler = MinMaxScaler()
        static = self.static_scaler.fit_transform(static)

        tasks = self._make_conditional_tasks(X, static, y, group_ids, t_win)
        if len(tasks) == 0:
            tasks = self._make_random_tasks(X, static, y, t_win)

        np.random.seed(self.config.random_seed)
        idx = np.random.permutation(len(tasks))
        test_n = max(1, int(len(tasks) * test_split))
        train_tasks = [tasks[i] for i in idx[test_n:]]
        test_tasks = [tasks[i] for i in idx[:test_n]]
        print(f"Tasks: train={len(train_tasks)}, test={len(test_tasks)}", flush=True)
        return train_tasks, test_tasks

    def denorm(self, x):
        """归一化 → 物理速度三分量 (m/s), 逐通道 sqrt 逆."""
        d = torch.zeros_like(x)
        for c in range(x.shape[1]):
            raw = x[:, c].cpu().numpy().flatten().reshape(-1, 1)
            orig = self.target_scaler.inverse_transform(raw).flatten()
            d[:, c] = torch.tensor(orig, dtype=x.dtype, device=x.device).view_as(x[:, c])
        return d


# ──────────────────────────────────────────────────────────
class VelocityMAML_Trainer(PressureMAML_Trainer):
    """复用 MAML 逻辑, 仅覆盖评估以输出 m/s 指标(三分量合并)."""

    def evaluate_fewshot(self, test_tasks):
        """在测试任务上少样本适应后预测三分量，denorm 回 m/s 后计算 RMSE/MAE（三分量合并；R² 阈值问题见 compute_metrics）。"""
        self.model.eval()
        rmses, maes, r2s = [], [], []
        for idx, task in enumerate(test_tasks):
            n = self.cfg.support_samples
            sup_x = torch.FloatTensor(task['spatial'][:n]).to(self.dev)
            sup_s = torch.FloatTensor(task['static'][:n]).to(self.dev)
            sup_t = torch.FloatTensor(task['time'][:n]).to(self.dev)
            sup_y = self.proc.norm(torch.FloatTensor(task['target'][:n]).to(self.dev))
            qry_x = torch.FloatTensor(task['spatial'][n:]).to(self.dev)
            qry_s = torch.FloatTensor(task['static'][n:]).to(self.dev)
            qry_t = torch.FloatTensor(task['time'][n:]).to(self.dev)
            qry_y_raw = torch.FloatTensor(task['target'][n:]).to(self.dev)

            adapted = self.adapt(sup_x, sup_s, sup_t, sup_y)
            adapted.eval()
            with torch.no_grad():
                pred = adapted(qry_x, qry_s, qry_t)
            # load 时 target 已归一化, 需 denorm 回物理速度再比较 (三分量合并)
            y_true = self.proc.denorm(qry_y_raw).cpu().numpy()
            y_pred = self.proc.denorm(pred).cpu().numpy()
            rmse, mae, r2 = compute_metrics(y_true, y_pred)
            rmses.append(rmse); maes.append(mae); r2s.append(r2)
            print(f"Task {idx+1}: RMSE={rmse:.3e} m/s, MAE={mae:.3e} m/s, R2={r2:.4f}")
        return rmses, maes, r2s


# ──────────────────────────────────────────────────────────
def main():
    """命令行入口：解析参数→加载数据→划分 meta-train/val/test→训练→加载最佳模型→测试评估并写 summary.json（m/s）与 loss.png。"""
    import argparse
    ap = argparse.ArgumentParser(description="MAML CNN+LSTM 达西速度三分量代理模型")
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--stride', type=int, default=None)
    ap.add_argument('--n-bins', type=int, default=5)
    ap.add_argument('--data-file', type=str, default=None)
    ap.add_argument('--n-static', type=int, default=None)
    ap.add_argument('--model-dir', type=str, default=None)
    ap.add_argument('--results-dir', type=str, default=None)
    ap.add_argument("--data-root", default=None, help="MAT data directory")
    args = ap.parse_args()

    cfg = VelocityConfig()
    if args.data_root is not None: cfg.data_root = os.path.abspath(args.data_root)
    if args.epochs is not None:
        cfg.num_meta_epochs = args.epochs
    if args.stride is not None:
        cfg.window_stride = args.stride
    if args.data_file is not None:
        cfg.data_file = args.data_file
    if args.n_static is not None:
        cfg.n_static_features = args.n_static
    if args.model_dir is not None:
        cfg.model_dir = args.model_dir
    if args.results_dir is not None:
        cfg.results_dir = args.results_dir
    np.random.seed(cfg.random_seed)
    torch.manual_seed(cfg.random_seed)

    proc = VelocityDataProcessor(cfg)
    train_tasks, test_tasks = proc.load(test_split=0.3, n_bins=args.n_bins)

    if len(train_tasks) == 0:
        print("[ERROR] No training tasks")
        return

    trainer = VelocityMAML_Trainer(cfg, proc)
    np.random.shuffle(train_tasks)
    n_val = max(1, int(len(train_tasks) * 0.2))
    val_tasks = train_tasks[:n_val]
    meta_train_tasks = train_tasks[n_val:]
    print(f"Meta-train={len(meta_train_tasks)}, Meta-val={len(val_tasks)}, Test={len(test_tasks)}")

    train_losses, val_losses = trainer.train(meta_train_tasks, val_tasks=val_tasks)
    trainer.load_best_model()

    print("\n===== Test Set Evaluation (MAML 少样本适应) =====")
    rmses, maes, r2s = trainer.evaluate_fewshot(test_tasks)
    avg_rmse = np.mean(rmses); avg_mae = np.mean(maes); avg_r2 = np.nanmean(r2s)
    print(f"\nAverage: RMSE={avg_rmse:.3e} m/s, MAE={avg_mae:.3e} m/s, R2={avg_r2:.4f}")

    os.makedirs(cfg.results_dir, exist_ok=True)
    with open(os.path.join(cfg.results_dir, 'summary.json'), 'w') as f:
        json.dump({'avg_RMSE_mps': float(avg_rmse), 'avg_MAE_mps': float(avg_mae),
                   'avg_R2': float(avg_r2), 'per_task_R2': [float(r) for r in r2s]}, f, indent=2)

    plt.figure(); plt.plot(train_losses, label='Train')
    val_x = [(i + 1) * 5 for i in range(len(val_losses))]
    plt.plot(val_x, val_losses, 'o-', label='Val'); plt.legend()
    plt.xlabel('Epoch'); plt.ylabel('MSE')
    plt.savefig(os.path.join(cfg.results_dir, 'loss.png')); plt.close()
    print(f"[DONE] Results in {cfg.results_dir}/")


if __name__ == '__main__':
    main()
