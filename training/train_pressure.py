"""train_pressure.py — 压力注采压差场 MAML 代理模型 (CNN+LSTM, 同温度场)
==========================================================================
复用温度场(model2)的 CNN encoder + LSTM + CNN decoder 架构, 输入 10 帧历史
压差场 + 21维参数 → 预测下一帧压差场, 自回归 rollout 逐帧。

与温度场的差异:
  - 数据 = 压差场 Δp(去静水压), 非温度
  - 目标/输入归一化 = 符号保留 sqrt + MinMax (压差有正负+井旁长尾)
  - 输入历史帧也归一化 (压差量纲 ~1e7 Pa, 需归一化才数值稳定)

用法:
  python train_pressure.py --epochs 200
"""
import os, sys, glob, copy, json, warnings
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import h5py
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(__file__))
from model2 import TemperatureModel, MAMLConfig, compute_metrics

warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────────────────
class PressureScaler:
    """符号保留 sqrt 变换 + MinMaxScaler (物理 Pa ↔ 归一化)."""

    def __init__(self):
        """初始化 MinMaxScaler(feature_range=(0,1))。"""
        self.mm = MinMaxScaler(feature_range=(0, 1))

    def fit(self, x_phys):
        """在 sign(x)*sqrt(|x|) 空间拟合全局 MinMax。"""
        s = np.sign(x_phys) * np.sqrt(np.abs(x_phys))
        self.mm.fit(s.reshape(-1, 1))
        return self

    def transform(self, x_phys):
        """物理值 → 归一化 [0,1]（符号保留 sqrt 后 MinMax）。"""
        s = np.sign(x_phys) * np.sqrt(np.abs(x_phys))
        return self.mm.transform(s.reshape(-1, 1)).reshape(x_phys.shape).astype(np.float32)

    def inverse_transform(self, x_norm):
        """归一化值 → 物理 Pa（MinMax 逆变换后 sign(s)*s²）。"""
        s = self.mm.inverse_transform(x_norm.reshape(-1, 1)).reshape(x_norm.shape)
        return (np.sign(s) * (s ** 2)).astype(np.float32)


class PressureConfig(MAMLConfig):
    """压力（压差场 Δp）训练配置：数据文件/权重与结果目录/滑窗与 MAML 超参数（覆盖 MAMLConfig 默认值）。"""
    def __init__(self):
        """在 MAMLConfig 默认值上覆盖压力专用配置：data_file、model_dir/results_dir 与压力训练窗口参数（stride=5, max_windows=5000 等）。"""
        super().__init__()
        self.data_file = 'one_16x16x16_913_pressure.mat'
        self.model_dir = 'maml_models_pressure_film'          # 压力模型检查点目录
        self.results_dir = 'final_results_pressure_film'      # 压力评估结果目录
        self.sequence_length = 10  # 回退: 显式时间特征取代长seq(长seq盲猜周期频率导致相位漂移)
        self.window_stride = 5          # 逐帧采样, stride=5 覆盖 1 年周期(18.25步)
        self.max_windows = 5000
        self.num_tasks = 5000
        self.support_samples = 2
        self.query_samples = 2
        self.inner_lr = 0.01
        self.inner_steps = 5
        self.meta_lr = 0.001
        self.meta_batch_size = 4        # 提速
        self.num_meta_epochs = 200
        self.decoder_latent_size = 2
        self.decoder_latent_ch = 8


# ──────────────────────────────────────────────────────────
class PressureDataProcessor:
    """镜像 model2.DataProcessor, 但读压差场 + PressureScaler + 输入也归一化."""

    def __init__(self, config):
        """初始化空的 target/static scaler 与损失权重（由 load() 填充）。"""
        self.config = config
        self.target_scaler = None
        self.static_scaler = None
        self.loss_weight = None

    def load(self, test_split=0.3, n_bins=5):
        """读取压力 .mat（通道 0，Pa），计算 √空间振幅敏感度权重；符号保留 sqrt+MinMax 变换后构建 10 帧滑窗与分箱条件任务，划分 train/test。"""
        path = os.path.join(self.config.data_root.strip(), self.config.data_file.strip())
        with h5py.File(path, 'r') as f:
            dl = f['dl_dataset']
            static = dl['static_features'][:].T.astype(np.float32)   # (100, 21)
            field = dl['field_sequences'][:, 0, :, :].astype(np.float32)  # (4096, 913, 100)
            dims = dl['spatial_dims'][:].flatten().astype(int)
        D, H, W = int(dims[0]), int(dims[1]), int(dims[2])
        self.config.spatial_dims = (D, H, W)
        n = static.shape[0]
        T_total = field.shape[1]

        # 逐帧压差场 (100, 913, D, H, W)
        field = field.reshape(D, H, W, T_total, n).transpose(4, 3, 0, 1, 2)
        print(f"Grid: {D}x{H}x{W}, 时间步: {T_total}, 样本: {n}")
        print(f"逐帧压差场(物理): 范围 [{field.min():.4g}, {field.max():.4g}] Pa, std={field.std():.4g} Pa")

        # ── 参数敏感度加权: 放大井筒抽降尖峰(参数敏感)区域的损失权重 ──
        # 压差场周期振荡, 用"每点时间方向振幅(sqrt空间)的跨样本 std"衡量参数敏感度
        if self.config.use_loss_weight:
            s = np.sign(field) * np.sqrt(np.abs(field))   # sqrt 空间(与归一化一致)
            amp = s.std(axis=1)                            # (n, D, H, W) 每点压差振幅
            sens = amp.std(axis=0)                         # (D, H, W) 跨样本敏感度
            baseline = float(np.median(sens)) + 1e-6
            w = (sens + baseline).astype(np.float32)
            w = w / w.mean()
            self.loss_weight = w
            print(f"[loss-weight] 敏感度范围 [{sens.min():.4f}, {sens.max():.4f}], "
                  f"权重范围 [{w.min():.4f}, {w.max():.4f}] (均值1)")
        else:
            self.loss_weight = None

        # 符号保留 sqrt + MinMax (输入帧和目标共用同一 scaler)
        self.target_scaler = PressureScaler().fit(field.flatten())
        field = self.target_scaler.transform(field)   # (n, T, D, H, W) 归一化
        print(f"归一化压差场: 范围 [{field.min():.4f}, {field.max():.4f}]")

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
        print(f"滑动窗口: {nw} 个 (stride={stride}, seq={seq})")

        X = np.empty((nw, seq, 1, D, H, W), dtype=np.float32)
        y = np.empty((nw, 1, D, H, W), dtype=np.float32)
        s_win = np.empty((nw, static.shape[1]), dtype=np.float32)
        t_win = np.empty((nw, seq), dtype=np.int64)
        for i in range(nw):
            s, t = int(pairs[i, 0]), int(pairs[i, 1])
            X[i, :, 0] = field[s, t:t + seq]
            y[i, 0] = field[s, t + seq]
            s_win[i] = static[s]
            t_win[i] = np.arange(t, t + seq)
        static = s_win
        del field

        # 分箱 (T_inj × 总流量)
        # ONE(21维): idx 1..10 为 10 口生产井流量; DF(7维): idx 1..6 为 6 口泵井流量
        inj_temp = static[:, 0].copy()
        rate_end = 11 if self.config.n_static_features == 21 else self.config.n_static_features
        inj_rate = static[:, 1:rate_end].sum(axis=1)
        temp_bins = np.linspace(inj_temp.min(), inj_temp.max(), n_bins + 1)
        rate_bins = np.linspace(inj_rate.min(), inj_rate.max(), n_bins + 1)
        temp_bins[-1] += 1e-6; rate_bins[-1] += 1e-6
        group_ids = (np.digitize(inj_temp, temp_bins) - 1) * n_bins + \
                    (np.digitize(inj_rate, rate_bins) - 1)
        print(f"Bins (n_bins={n_bins}): {len(np.unique(group_ids))} groups")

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
        print(f"Tasks: train={len(train_tasks)}, test={len(test_tasks)}")
        return train_tasks, test_tasks

    def _make_random_tasks(self, X, s, y, t):
        """把连续窗口按 support+query 个一组随机切成任务。"""
        required = self.config.support_samples + self.config.query_samples
        n_total = len(X)
        max_tasks = min(self.config.num_tasks, n_total // required)
        tasks = []
        for i in range(max_tasks):
            start = i * required; end = start + required
            tasks.append({'spatial': X[start:end], 'static': s[start:end],
                          'target': y[start:end], 'time': t[start:end], 'id': i})
        print(f"Random tasks: {len(tasks)}")
        return tasks

    def _make_conditional_tasks(self, X, s, y, group_ids, t):
        """按 (T_inj, 总流量) 分箱分组，在组内组成条件任务。"""
        tasks, task_id = [], 0
        required = self.config.support_samples + self.config.query_samples
        for g in np.unique(group_ids):
            sample_idx = np.where(group_ids == g)[0]
            if len(sample_idx) < required:
                continue
            for i in range(len(sample_idx) // required):
                start = i * required; end = start + required
                idx = sample_idx[start:end]
                tasks.append({'spatial': X[idx], 'static': s[idx],
                              'target': y[idx], 'time': t[idx], 'id': task_id})
                task_id += 1
                if task_id >= self.config.num_tasks:
                    break
            if task_id >= self.config.num_tasks:
                break
        print(f"Conditional tasks: {len(tasks)}")
        return tasks

    def norm(self, x):
        # 已在 load 时归一化, 训练/评估直接返回
        """数据在 load 时已归一化，直接原样返回。"""
        return x

    def denorm(self, x):
        # 归一化 → 物理压差场 (sqrt 逆)
        """归一化空间 → 物理压差 Δp (Pa)，sign(s)*s² 逆变换。"""
        d = torch.zeros_like(x)
        raw = x[:, 0].cpu().numpy().flatten().reshape(-1, 1)
        orig = self.target_scaler.inverse_transform(raw).flatten()
        d[:, 0] = torch.tensor(orig, dtype=x.dtype, device=x.device).view_as(x[:, 0])
        return d


# ──────────────────────────────────────────────────────────
class PressureMAML_Trainer:
    """复用 model2 的 MAML 逻辑, 模型用 TemperatureModel(CNN+LSTM)."""

    def __init__(self, config, processor):
        """创建模型/Adam 优化器/带权 MSE 损失（loss_weight 取 data processor 的敏感度图）。"""
        self.cfg = config
        self.proc = processor
        self.dev = torch.device(config.device)
        self.model = TemperatureModel(config).to(self.dev)
        self.opt = optim.Adam(self.model.parameters(), lr=config.meta_lr,
                              weight_decay=config.weight_decay)
        self.criterion = nn.MSELoss()
        lw = getattr(self.proc, 'loss_weight', None)
        self.loss_weight = torch.FloatTensor(lw).to(self.dev) if lw is not None else None
        self.train_losses, self.val_losses = [], []
        self.best_ckpt_path = None

    def loss_fn(self, pred, target):
        """参数敏感度加权 MSE (归一化空间)."""
        if self.loss_weight is None:
            return self.criterion(pred, target)
        return (((pred - target) ** 2) * self.loss_weight).mean()

    def adapt(self, sup_x, sup_s, sup_t, sup_y):
        """内循环少样本适应：deepcopy 模型在 support 上 SGD(inner_lr) 更新 inner_steps 步。"""
        adapted = copy.deepcopy(self.model)
        adapted.train()
        opt_inner = optim.SGD(adapted.parameters(), lr=self.cfg.inner_lr)
        for _ in range(self.cfg.inner_steps):
            pred = adapted(sup_x, sup_s, sup_t)
            loss = self.loss_fn(pred, sup_y)
            opt_inner.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(adapted.parameters(), self.cfg.grad_clip)
            opt_inner.step()
        return adapted

    def meta_step(self, batch):
        """外循环一步：逐任务 adapt(support) 并在 query 上求加权 MSE，梯度累加后裁剪并 Adam 更新。"""
        self.opt.zero_grad()
        meta_loss = 0.0
        for task in batch:
            n = self.cfg.support_samples
            sup_x, sup_s = task['spatial'][:n], task['static'][:n]
            sup_t = task['time'][:n]
            sup_y = task['target'][:n]
            qry_x, qry_s = task['spatial'][n:], task['static'][n:]
            qry_t = task['time'][n:]
            qry_y = task['target'][n:]

            adapted = self.adapt(sup_x, sup_s, sup_t, sup_y)
            pred = adapted(qry_x, qry_s, qry_t)
            loss_q = self.loss_fn(pred, qry_y)
            loss_q.backward()
            for mp, ap in zip(self.model.parameters(), adapted.parameters()):
                if ap.grad is not None:
                    if mp.grad is None:
                        mp.grad = ap.grad.clone()
                    else:
                        mp.grad += ap.grad
            meta_loss += loss_q.item()
        meta_loss /= len(batch)
        nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.opt.step()
        return meta_loss

    def train(self, train_tasks, val_tasks):
        """元训练主循环：按 meta_batch 训练、每 5 epoch 验证、保存最优检查点、patience 早停。"""
        best_val, patience = float('inf'), 0
        for epoch in range(self.cfg.num_meta_epochs):
            np.random.shuffle(train_tasks)
            self.model.train()
            epoch_loss, batches = 0.0, 0
            for i in range(0, len(train_tasks), self.cfg.meta_batch_size):
                batch_tasks = train_tasks[i:i + self.cfg.meta_batch_size]
                if not batch_tasks:
                    continue
                tensor_batch = []
                for t in batch_tasks:
                    x = torch.FloatTensor(t['spatial']).to(self.dev)
                    s = torch.FloatTensor(t['static']).to(self.dev)
                    tm = torch.FloatTensor(t['time']).to(self.dev)
                    y = torch.FloatTensor(t['target']).to(self.dev)
                    y = self.proc.norm(y)
                    tensor_batch.append({'spatial': x, 'static': s, 'time': tm, 'target': y})
                loss = self.meta_step(tensor_batch)
                epoch_loss += loss
                batches += 1
            avg_train = epoch_loss / max(batches, 1)
            self.train_losses.append(avg_train)

            if (epoch + 1) % 5 == 0 or epoch == 0:
                val_loss = self.validate(val_tasks)
                self.val_losses.append(val_loss)
                if val_loss < best_val:
                    best_val = val_loss
                    patience = 0
                    self.save(epoch, val_loss)
                    print(f"[BEST] Epoch {epoch+1}: val={val_loss:.6f}")
                else:
                    patience += 1
                    if patience >= self.cfg.patience:
                        print(f"Early stop at {epoch+1}")
                        break
                print(f"Epoch {epoch+1}/{self.cfg.num_meta_epochs} | Train {avg_train:.6f} | Val {val_loss:.6f}")
            else:
                print(f"Epoch {epoch+1}/{self.cfg.num_meta_epochs} | Train {avg_train:.6f}")
            sys.stdout.flush()
        return self.train_losses, self.val_losses

    def validate(self, val_tasks):
        """验证任务上（先 support 适应再算 query 加权损失）返回平均验证损失。"""
        self.model.eval()
        total, n_tasks = 0.0, 0
        for t in val_tasks:
            n = self.cfg.support_samples
            sup_x = torch.FloatTensor(t['spatial'][:n]).to(self.dev)
            sup_s = torch.FloatTensor(t['static'][:n]).to(self.dev)
            sup_t = torch.FloatTensor(t['time'][:n]).to(self.dev)
            sup_y = self.proc.norm(torch.FloatTensor(t['target'][:n]).to(self.dev))
            qry_x = torch.FloatTensor(t['spatial'][n:]).to(self.dev)
            qry_s = torch.FloatTensor(t['static'][n:]).to(self.dev)
            qry_t = torch.FloatTensor(t['time'][n:]).to(self.dev)
            qry_y = self.proc.norm(torch.FloatTensor(t['target'][n:]).to(self.dev))
            adapted = self.adapt(sup_x, sup_s, sup_t, sup_y)
            adapted.eval()
            with torch.no_grad():
                pred = adapted(qry_x, qry_s, qry_t)
            total += self.loss_fn(pred, qry_y).item()
            n_tasks += 1
        self.model.train()
        return total / max(n_tasks, 1)

    def evaluate_fewshot(self, test_tasks):
        """在测试任务上少样本适应后预测，denorm 回物理 Pa → RMSE/MAE/R²(kPa)。"""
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
            # 注意: load 时 target 已归一化, 需 denorm 回物理压差场再比较
            y_true = self.proc.denorm(qry_y_raw).cpu().numpy()
            y_pred = self.proc.denorm(pred).cpu().numpy()
            rmse, mae, r2 = compute_metrics(y_true[:, 0], y_pred[:, 0])
            rmses.append(rmse); maes.append(mae); r2s.append(r2)
            print(f"Task {idx+1}: RMSE={rmse/1e3:.2f} kPa, MAE={mae/1e3:.2f} kPa, R2={r2:.4f}")
        return rmses, maes, r2s

    def save(self, epoch, val_loss):
        """保存检查点（model_state/optimizer/val_loss/target_scaler_mm/static_scaler）。"""
        os.makedirs(self.cfg.model_dir, exist_ok=True)
        path = f'{self.cfg.model_dir}/maml_epoch{epoch+1}_val{val_loss:.6f}.pth'
        torch.save({'epoch': epoch, 'model_state': self.model.state_dict(),
                     'optimizer': self.opt.state_dict(), 'val_loss': val_loss,
                     'target_scaler_mm': self.proc.target_scaler.mm,
                     'static_scaler': self.proc.static_scaler}, path)
        self.best_ckpt_path = path

    def load_best_model(self):
        """加载最优检查点（本轮最佳或按文件名 val 最小），恢复 target_scaler_mm。"""
        if self.best_ckpt_path is not None and os.path.exists(self.best_ckpt_path):
            best_path = self.best_ckpt_path
        else:
            models = glob.glob(os.path.join(self.cfg.model_dir, 'maml_epoch*.pth'))
            if not models:
                print("[WARN] No saved models found")
                return self.model
            best_path = min(models, key=lambda x: float(x.split('_val')[1].replace('.pth', '')))
        print(f"Load best: {best_path}")
        ckpt = torch.load(best_path, map_location=self.cfg.device, weights_only=False)
        best_model = TemperatureModel(self.cfg).to(self.cfg.device)
        best_model.load_state_dict(ckpt['model_state'])
        if 'target_scaler_mm' in ckpt:
            self.proc.target_scaler.mm = ckpt['target_scaler_mm']
        self.model = best_model
        return best_model


# ──────────────────────────────────────────────────────────
def main():
    """命令行入口：解析参数→加载数据→划分 meta-train/val/test→训练→加载最佳模型→测试评估并写 summary.json 与 loss.png。"""
    import argparse
    ap = argparse.ArgumentParser(description="MAML CNN+LSTM 压力逐帧压差场代理模型")
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--stride', type=int, default=None)
    ap.add_argument('--n-bins', type=int, default=5)
    ap.add_argument('--data-file', type=str, default=None, help='数据文件名')
    ap.add_argument('--n-static', type=int, default=None, help='静态特征维数 (默认 21)')
    ap.add_argument('--model-dir', type=str, default=None, help='检查点目录')
    ap.add_argument('--results-dir', type=str, default=None, help='结果目录')
    ap.add_argument("--data-root", default=None, help="MAT data directory")
    args = ap.parse_args()

    cfg = PressureConfig()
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

    proc = PressureDataProcessor(cfg)
    train_tasks, test_tasks = proc.load(test_split=0.3, n_bins=args.n_bins)

    if len(train_tasks) == 0:
        print("[ERROR] No training tasks")
        return

    trainer = PressureMAML_Trainer(cfg, proc)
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
    print(f"\nAverage: RMSE={avg_rmse/1e3:.2f} kPa, MAE={avg_mae/1e3:.2f} kPa, R2={avg_r2:.4f}")

    os.makedirs(cfg.results_dir, exist_ok=True)
    with open(os.path.join(cfg.results_dir, 'summary.json'), 'w') as f:
        json.dump({'avg_RMSE_Pa': float(avg_rmse), 'avg_MAE_Pa': float(avg_mae),
                   'avg_R2': float(avg_r2),
                   'avg_RMSE_kPa': float(avg_rmse / 1e3),
                   'per_task_R2': [float(r) for r in r2s]}, f, indent=2)

    plt.figure(); plt.plot(train_losses, label='Train')
    val_x = [(i + 1) * 5 for i in range(len(val_losses))]
    plt.plot(val_x, val_losses, 'o-', label='Val'); plt.legend()
    plt.xlabel('Epoch'); plt.ylabel('MSE')
    plt.savefig(os.path.join(cfg.results_dir, 'loss.png')); plt.close()
    print(f"[DONE] Results in {cfg.results_dir}/")


if __name__ == '__main__':
    main()
