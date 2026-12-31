"""model2.py — MAML 温度场代理模型训练（16³ 规则网格, 913 步）

本文件同时提供公共定义（train_pressure.py / train_velocity.py 复用）:
  - MAMLConfig       : 数据/模型/训练超参数与默认路径（data_root 默认 <项目根>/data_processing/转换后）
  - FiLM / TemperatureModel : CNN 编码器 + FiLM + LSTM + 反卷积解码器（三场共用，与 surrogate/cnn_lstm_model.py 一致）
  - DataProcessor    : 温度 .mat → 10 帧滑动窗口 + 分箱条件任务，norm/denorm 为 MinMax 目标归一化
  - MAML_Trainer     : 一阶 MAML（support 内循环 SGD 适应 + query 梯度更新）、验证早停、检查点与少样本评估
  - compute_metrics  : RMSE / MAE / R²

用法:
  python -m training.model2 [--data-root DIR] [--data-file NAME] [--n-static N]
                            [--epochs N] [--stride N] [--n-bins N]
                            [--model-dir DIR] [--results-dir DIR]
  默认数据: data_processing/转换后/one_16x16x16_913.mat（温度 K，MinMax 到 [0,1] 训练；
  输入帧保持原始 K）。权重/评估默认写到当前目录下 model_dir / results_dir。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os, json, glob, copy, warnings, h5py
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings('ignore')

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_HERE, '..'))


class MAMLConfig:
    """温度训练与公共超参数配置（数据路径 data_root、数据文件、模型目录、滑窗/任务/MAML 超参数、随机种子等）。"""
    def __init__(self):
        # 相对项目根目录解析: <项目根>/data_processing/转换后（可用 --data-root 覆盖）
        """设置数据根目录（相对项目根 data_processing/转换后，可 --data-root 覆盖）、数据文件、滑窗(10)、时间特征(6, period 18.25, pump 6.65)与 MAML 默认超参数。"""
        self.data_root = os.path.join(_PROJECT_ROOT, 'data_processing', '转换后')
        self.data_file = 'one_16x16x16_913.mat'
        self.sequence_length = 10  # 回退: 显式时间特征取代长seq(长seq导致rollout冻结)
        self.period_step = 18.25        # 1年周期 = 365天/20天
        self.pump_step = 133.0 / 20.0   # 注采期133天 = 6.65步 (0-133天注采, 133-365天停注)
        self.time_feat_dim = 6
        self.n_time = 913
        self.spatial_dims = (16, 16, 16)
        self.n_static_features = 21
        self.model_dir = 'maml_models_film'          # 温度模型检查点目录
        self.results_dir = 'final_results_film'      # 温度评估结果目录
        self.n_output_channels = 1
        self.n_input_channels = 1
        self.meta_batch_size = 2
        self.num_meta_epochs = 200
        self.inner_lr = 0.01
        self.meta_lr = 0.001
        self.inner_steps = 5
        self.num_tasks = 500
        self.support_samples = 2
        self.query_samples = 2
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.random_seed = 42
        self.patience = 50
        self.grad_clip = 1.0
        self.weight_decay = 0.0   # 根因修复: weight_decay+Adam自适应把static/encoder权重碾为0
        self.dropout_rate = 0.1
        self.lstm_hidden_size = 64
        self.normalize_targets = True
        self.normalize_static = True
        self.use_loss_weight = True   # 参数敏感度加权损失: 放大井筒附近参数信号
        self.decoder_latent_size = 2
        self.decoder_latent_ch = 8
        # 913 步 → 滑动窗口 (stride 控制窗口密度, max_windows 控内存)
        self.window_stride = 20
        self.max_windows = 2000
        self.temp_feature_idx = 0


class FiLM(nn.Module):
    """FiLM 特征线性调制: 用 static embedding 生成 scale/shift, 调制 encoder 每层特征.
    使 21 维注采参数强制、直接地影响空间特征, 而非弱拼接到 LSTM 输入.
    scale 用 (1+gamma) 使初始化接近恒等映射. """
    def __init__(self, emb_dim, n_ch):
        """scale/shift 两个线性层（emb_dim→n_ch），用于逐通道 FiLM 调制。"""
        super().__init__()
        self.scale = nn.Linear(emb_dim, n_ch)
        self.shift = nn.Linear(emb_dim, n_ch)

    def forward(self, x, emb):
        """x: (B,C,D,H,W) 特征图，emb: (B,emb_dim) → x*(1+γ)+β。"""
        gamma = self.scale(emb).view(emb.size(0), -1, 1, 1, 1)
        beta = self.shift(emb).view(emb.size(0), -1, 1, 1, 1)
        return x * (1.0 + gamma) + beta


class TemperatureModel(nn.Module):
    """CNN 编码器 + FiLM + LSTM + 反卷积解码器（三场共用；与 surrogate/cnn_lstm_model.py 一致）。"""
    def __init__(self, config):
        """构建 CNN 编码器、静态嵌入、FiLM、LSTM 与反卷积解码器。"""
        super().__init__()
        self.config = config

        # CNN encoder 拆分为手动前向, 以在 GroupNorm 后插入 FiLM 调制
        self.conv1 = nn.Conv3d(config.n_input_channels, 16, 3, padding=1)
        self.gn1 = nn.GroupNorm(4, 16)
        self.conv2 = nn.Conv3d(16, 32, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, 32)
        self.conv3 = nn.Conv3d(32, 64, 3, padding=1)
        self.gn3 = nn.GroupNorm(16, 64)
        self.pool = nn.MaxPool3d(2)
        self.avgpool = nn.AdaptiveAvgPool3d((2, 2, 2))
        self.enc_dim = 64 * 8

        # static 编码: 加宽到 128 维, 供 FiLM 与 LSTM 时序路径使用
        self.static_emb_dim = 128
        self.static_enc = nn.Sequential(
            nn.Linear(config.n_static_features, 128), nn.ReLU(), nn.Dropout(config.dropout_rate),
            nn.Linear(128, self.static_emb_dim)
        )
        self.film1 = FiLM(self.static_emb_dim, 16)
        self.film2 = FiLM(self.static_emb_dim, 32)
        self.film3 = FiLM(self.static_emb_dim, 64)

        self.lstm = nn.LSTM(self.enc_dim + self.static_emb_dim + config.time_feat_dim,
                            config.lstm_hidden_size, 2,
                            batch_first=True, dropout=config.dropout_rate)

        L = config.decoder_latent_size
        latent_dim = config.decoder_latent_ch * L * L * L

        self.decoder_proj = nn.Sequential(
            nn.Linear(config.lstm_hidden_size, 256), nn.ReLU(), nn.Dropout(config.dropout_rate),
            nn.Linear(256, latent_dim), nn.ReLU(),
        )

        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose3d(config.decoder_latent_ch, 32, 3, stride=2, padding=1, output_padding=1),
            nn.GroupNorm(8, 32), nn.ReLU(),
            nn.ConvTranspose3d(32, 16, 3, stride=2, padding=1, output_padding=1),
            nn.GroupNorm(4, 16), nn.ReLU(),
            nn.ConvTranspose3d(16, config.n_output_channels, 3, stride=2, padding=1, output_padding=1),
        )

    def time_features(self, t):
        """t: (B, T) 绝对时间步 (float tensor, 与 x 同设备) -> (B, T, time_feat_dim)
        显式时间/周期编码: 绝对时间 + 1年相位 + 注采开关 + 半年谐波."""
        cfg = self.config
        tf = t.float()
        tn = tf / (cfg.n_time - 1)                                # 0~1 绝对时间(单调趋势)
        ph = 2.0 * np.pi * tf / cfg.period_step                   # 1年相位角
        is_pump = ((tf % cfg.period_step) < cfg.pump_step).float()  # 注采/停注开关
        feat = torch.stack([tn, torch.sin(ph), torch.cos(ph), is_pump,
                            torch.sin(2 * ph), torch.cos(2 * ph)], dim=-1)
        return feat

    def encode_frame(self, x, s_emb):
        """单帧 CNN 编码 + FiLM 调制. x: (B,1,D,H,W) -> (B, enc_dim)."""
        h = self.conv1(x)
        h = self.gn1(h)
        h = self.film1(h, s_emb)
        h = F.relu(h)
        h = self.pool(h)

        h = self.conv2(h)
        h = self.gn2(h)
        h = self.film2(h, s_emb)
        h = F.relu(h)
        h = self.pool(h)

        h = self.conv3(h)
        h = self.gn3(h)
        h = self.film3(h, s_emb)
        h = F.relu(h)
        h = self.pool(h)

        h = self.avgpool(h)
        return h.view(h.size(0), -1)

    def forward(self, x, s, t=None):
        """x: (B,T,C_in,16,16,16)，s: (B,n_static)，t: (B,T) 时间步 → 下一帧 (B,C_out,16,16,16) 归一化场。"""
        B, T = x.shape[0], x.shape[1]
        L = self.config.decoder_latent_size

        s_emb = self.static_enc(s)   # (B, static_emb_dim)

        feats = []
        for i in range(T):
            feat = self.encode_frame(x[:, i], s_emb)
            feats.append(feat)
        feats = torch.stack(feats, dim=1)   # (B, T, enc_dim)

        s_seq = s_emb.unsqueeze(1).expand(-1, T, -1)   # (B, T, static_emb_dim)
        if t is not None:
            t_feat = self.time_features(t)
        else:
            t_feat = torch.zeros(B, T, self.config.time_feat_dim, device=x.device)
        combined = torch.cat([feats, s_seq, t_feat], dim=-1)
        out, _ = self.lstm(combined)
        out = out[:, -1]

        latent = self.decoder_proj(out)
        latent = latent.view(B, self.config.decoder_latent_ch, L, L, L)
        return self.decoder_conv(latent)


class DataProcessor:
    """温度场数据加载与预处理：.mat→滑动窗口→分箱条件任务；norm/denorm 为 MinMax 目标归一化。"""
    def __init__(self, config):
        """初始化空的 target/static scaler 与损失权重（由 load() 填充）。"""
        self.config = config
        self.target_scaler = None
        self.static_scaler = None
        self.loss_weight = None

    def load(self, test_split=0.3, n_bins=5, n_samples=None, n_time=None):
        """读取 .mat，计算敏感度损失权重，构建 10 帧滑动窗口与分箱条件任务，划分 train/test 任务列表。"""
        path = os.path.join(self.config.data_root.strip(), self.config.data_file.strip())
        with h5py.File(path, 'r') as f:
            dl = f['dl_dataset']
            static = dl['static_features'][:].T.astype(np.float32)   # (n_total, 21)
            total_time = dl['field_sequences'].shape[2]
            n_samples = n_samples or static.shape[0]
            n_time = n_time or total_time
            static = static[:n_samples]
            temp_raw = dl['field_sequences'][:, 0, 0:n_time, 0:n_samples]  # (N_spatial, n_time, n_samples)
            T_total, N = temp_raw.shape[1], temp_raw.shape[2]
            n = min(static.shape[0], N)
            static, temp_raw = static[:n], temp_raw[:, :, :n]
            dims = dl['spatial_dims'][:].flatten().astype(int)
            D, H, W = int(dims[0]), int(dims[1]), int(dims[2])
            self.config.spatial_dims = (D, H, W)
            print(f"Grid: {D}x{H}x{W}, 时间步: {T_total}, 样本: {n}")
            temp = temp_raw.reshape(D, H, W, T_total, n).transpose(4, 3, 0, 1, 2)  # (n, T, D, H, W)

        # ── 参数敏感度加权: 放大井筒附近(参数敏感)区域的损失权重 ──
        # 每点 50 年冷却量 dT 的跨样本 std 衡量"该点对 21 维参数的敏感度"
        if self.config.use_loss_weight:
            dT = temp[:, -1] - temp[:, 0]              # (n, D, H, W) 每样本 50 年冷却
            sens = dT.std(axis=0)                       # (D, H, W) 跨样本敏感度
            baseline = float(np.median(sens)) + 1e-6    # 基线, 避免背景点权重趋 0
            w = (sens + baseline).astype(np.float32)
            w = w / w.mean()                            # 归一化到均值 1
            self.loss_weight = w
            print(f"[loss-weight] 敏感度范围 [{sens.min():.4f}, {sens.max():.4f}] K, "
                  f"权重范围 [{w.min():.4f}, {w.max():.4f}] (均值1)")
        else:
            self.loss_weight = None

        seq = self.config.sequence_length
        stride = self.config.window_stride

        # ── 913 步 → 滑动窗口 (每个样本按 stride 取窗口) ──
        pairs = []
        for s in range(n):
            for t in range(0, T_total - seq, stride):
                pairs.append((s, t))
        pairs = np.array(pairs, dtype=np.int64)
        if len(pairs) > self.config.max_windows:
            rng = np.random.default_rng(self.config.random_seed)
            sel = rng.choice(len(pairs), self.config.max_windows, replace=False)
            pairs = pairs[sel]
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]   # 先按样本再按时间, 确定性
        nw = len(pairs)
        print(f"滑动窗口: {nw} 个 (stride={stride}, seq={seq})")

        X = np.empty((nw, seq, 1, D, H, W), dtype=np.float32)
        y = np.empty((nw, 1, D, H, W), dtype=np.float32)
        s_win = np.empty((nw, static.shape[1]), dtype=np.float32)
        t_win = np.empty((nw, seq), dtype=np.int64)
        for i in range(nw):
            s, t = int(pairs[i, 0]), int(pairs[i, 1])
            X[i, :, 0] = temp[s, t:t + seq]
            y[i, 0] = temp[s, t + seq]
            s_win[i] = static[s]
            t_win[i] = np.arange(t, t + seq)
        static = s_win
        del temp_raw, temp  # 释放 12GB 原始场, 只保留窗口 X/y

        # ── 分箱: T_inj (idx 0) × 总流量 ──
        # ONE(21维): idx 1..10 为 10 口生产井流量; DF(7维): idx 1..6 为 6 口泵井流量
        inj_temp = static[:, 0].copy()
        rate_end = 11 if self.config.n_static_features == 21 else self.config.n_static_features
        inj_rate = static[:, 1:rate_end].sum(axis=1)

        temp_min, temp_max = inj_temp.min(), inj_temp.max()
        rate_min, rate_max = inj_rate.min(), inj_rate.max()
        temp_bins = np.linspace(temp_min, temp_max, n_bins + 1)
        rate_bins = np.linspace(rate_min, rate_max, n_bins + 1)
        temp_bins[-1] += 1e-6; rate_bins[-1] += 1e-6

        temp_bin_ids = np.digitize(inj_temp, temp_bins) - 1
        rate_bin_ids = np.digitize(inj_rate, rate_bins) - 1
        group_ids = temp_bin_ids * n_bins + rate_bin_ids
        unique_groups = np.unique(group_ids)
        print(f"Bins (n_bins={n_bins}): {len(unique_groups)} groups")

        if self.config.normalize_static:
            self.static_scaler = MinMaxScaler()
            static = self.static_scaler.fit_transform(static)

        if self.config.normalize_targets:
            vals = y.flatten(); vals = vals[~np.isnan(vals)]
            self.target_scaler = MinMaxScaler(feature_range=(0, 1))
            self.target_scaler.fit(vals.reshape(-1, 1))
            print(f"Temp range: [{vals.min():.4f}, {vals.max():.4f}]")

        tasks = self._make_conditional_tasks(X, static, y, group_ids, t_win)
        if len(tasks) == 0:
            print("[WARN] No conditional tasks, using random split")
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
        """按 (T_inj, 总流量) 分箱分组，在组内按 support+query 个窗口组成条件任务。"""
        tasks, task_id = [], 0
        required = self.config.support_samples + self.config.query_samples
        for g in np.unique(group_ids):
            sample_idx = np.where(group_ids == g)[0]
            n_samples = len(sample_idx)
            if n_samples < required: continue
            max_tasks_in_group = n_samples // required
            for i in range(max_tasks_in_group):
                start = i * required; end = start + required
                idx = sample_idx[start:end]
                tasks.append({'spatial': X[idx], 'static': s[idx],
                              'target': y[idx], 'time': t[idx], 'id': task_id})
                task_id += 1
                if task_id >= self.config.num_tasks: break
            if task_id >= self.config.num_tasks: break
        print(f"Conditional tasks: {len(tasks)}")
        return tasks

    def norm(self, x):
        """目标 MinMax 归一化（x[:,0]，K → [0,1]）；normalize_targets=False 时原样返回。"""
        if not self.config.normalize_targets or self.target_scaler is None: return x
        n = torch.zeros_like(x)
        d = x[:, 0].cpu().numpy().flatten().reshape(-1, 1)
        t = self.target_scaler.transform(d).flatten()
        n[:, 0] = torch.tensor(t, dtype=x.dtype, device=x.device).view_as(x[:, 0])
        return n

    def denorm(self, x):
        """MinMax 反归一化（[0,1] → K）。"""
        if not self.config.normalize_targets or self.target_scaler is None: return x
        d = torch.zeros_like(x)
        raw = x[:, 0].cpu().numpy().flatten().reshape(-1, 1)
        orig = self.target_scaler.inverse_transform(raw).flatten()
        d[:, 0] = torch.tensor(orig, dtype=x.dtype, device=x.device).view_as(x[:, 0])
        return d


def compute_metrics(y_true, y_pred):
    """返回 (RMSE, MAE, R²)；仅当 np.var(y_true) > 1e-12 才计算 R²，否则返回 NaN（速度等 1e-9 量级物理量方差低于阈值 → R²=NaN，非预测异常）。"""
    yt, yp = y_true.flatten(), y_pred.flatten()
    rmse = np.sqrt(mean_squared_error(yt, yp))
    mae = mean_absolute_error(yt, yp)
    var = np.var(yt)
    r2 = r2_score(yt, yp) if var > 1e-12 else np.nan
    return rmse, mae, r2


class MAML_Trainer:
    """一阶 MAML 训练器：内循环适应 + 外循环梯度更新、验证早停、检查点保存与少样本测试评估。"""
    def __init__(self, config, processor):
        """创建模型/Adam 优化器/带权 MSE 损失，配置 device 与 loss_weight。"""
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
        """内循环少样本适应：deepcopy 基础模型，在 support 上 SGD(inner_lr) 更新 inner_steps 步，返回 adapted 模型。"""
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
        """外循环一步：对 meta_batch 内每个任务 adapt(support) 并在 query 上求损失，梯度累加到基础模型后裁剪并 Adam 更新。"""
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

            # 内循环: 在支持集上快速适应出任务特定参数 (FOMAML)
            adapted = self.adapt(sup_x, sup_s, sup_t, sup_y)

            # 外循环: 在查询集上对适应后的参数求损失, 梯度累加回元参数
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
        """元训练主循环：打乱任务按 meta_batch 训练，每 5 个 epoch 验证；val 创新低则保存检查点，连续 patience 次无提升早停。"""
        best_val = float('inf')
        patience = 0
        for epoch in range(self.cfg.num_meta_epochs):
            np.random.shuffle(train_tasks)
            self.model.train()
            epoch_loss, batches = 0.0, 0
            for i in range(0, len(train_tasks), self.cfg.meta_batch_size):
                batch_tasks = train_tasks[i:i+self.cfg.meta_batch_size]
                if not batch_tasks: continue
                tensor_batch = []
                for t in batch_tasks:
                    x = torch.FloatTensor(t['spatial']).to(self.dev)
                    s = torch.FloatTensor(t['static']).to(self.dev)
                    tm = torch.FloatTensor(t['time']).to(self.dev)
                    y = torch.FloatTensor(t['target']).to(self.dev)
                    y = self.proc.norm(y)
                    tensor_batch.append({'spatial': x, 'static': s, 'time': tm, 'target': y})
                loss = self.meta_step(tensor_batch)
                epoch_loss += loss; batches += 1
            avg_train = epoch_loss / max(batches, 1)
            self.train_losses.append(avg_train)

            if (epoch+1) % 5 == 0 or epoch == 0:
                val_loss = self.validate(val_tasks)
                self.val_losses.append(val_loss)
                if val_loss < best_val:
                    best_val = val_loss; patience = 0
                    self.save(epoch, val_loss)
                    print(f"[BEST] Epoch {epoch+1}: val={val_loss:.6f}")
                else:
                    patience += 1
                    if patience >= self.cfg.patience:
                        print(f"Early stop at {epoch+1}"); break
                print(f"Epoch {epoch+1}/{self.cfg.num_meta_epochs} | Train {avg_train:.6f} | Val {val_loss:.6f}")
            else:
                print(f"Epoch {epoch+1}/{self.cfg.num_meta_epochs} | Train {avg_train:.6f}")
            sys.stdout.flush()
        return self.train_losses, self.val_losses

    def validate(self, val_tasks):
        """在验证任务上（先 support 适应再算 query 加权损失）返回平均验证损失。"""
        self.model.eval()
        total = 0.0
        n_tasks = 0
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
        """MAML 少样本评估: 每个任务先在支持集内循环适应, 再在查询集上算指标."""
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
            y_true = qry_y_raw.cpu().numpy()
            y_pred = self.proc.denorm(pred).cpu().numpy()
            rmse, mae, r2 = compute_metrics(y_true[:, 0], y_pred[:, 0])
            rmses.append(rmse); maes.append(mae); r2s.append(r2)
            print(f"Task {idx+1}: RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")
        return rmses, maes, r2s

    def save(self, epoch, val_loss):
        """保存检查点 maml_epoch{N}_val{X}.pth（model_state/optimizer/val_loss/target_scaler）。"""
        os.makedirs(self.cfg.model_dir, exist_ok=True)
        path = f'{self.cfg.model_dir}/maml_epoch{epoch+1}_val{val_loss:.6f}.pth'
        torch.save({'epoch': epoch, 'model_state': self.model.state_dict(),
                     'optimizer': self.opt.state_dict(), 'val_loss': val_loss,
                     'target_scaler': self.proc.target_scaler}, path)
        self.best_ckpt_path = path

    def load_best_model(self):
        # 优先加载本轮训练保存的最佳检查点, 避免误加载历史遗留文件
        """加载最优检查点（本轮最佳或按文件名 val 最小），并恢复 target_scaler。"""
        if self.best_ckpt_path is not None and os.path.exists(self.best_ckpt_path):
            best_path = self.best_ckpt_path
        else:
            model_dir = self.cfg.model_dir
            models = glob.glob(os.path.join(model_dir, 'maml_epoch*.pth'))
            if not models:
                print("[WARN] No saved models found")
                return self.model
            models = [m for m in models if os.path.getsize(m) < 100 * 1024 * 1024]
            if not models:
                print("[WARN] No compatible models found")
                return self.model
            best_path = min(models, key=lambda x: float(x.split('_val')[1].replace('.pth','')))
        print(f"Load best: {best_path}")
        ckpt = torch.load(best_path, map_location=self.cfg.device, weights_only=False)
        best_model = TemperatureModel(self.cfg).to(self.cfg.device)
        best_model.load_state_dict(ckpt['model_state'])
        if 'target_scaler' in ckpt:
            self.proc.target_scaler = ckpt['target_scaler']
        self.model = best_model
        return best_model


def main():
    """命令行入口：解析参数→加载数据→划分 meta-train/val/test→训练→加载最佳模型→测试评估并写 summary.json 与 loss.png。"""
    import argparse
    ap = argparse.ArgumentParser(description="MAML CNN+LSTM 温度场代理模型训练")
    ap.add_argument('--samples', type=int, default=None, help='训练用样本数 (默认 None=全部)')
    ap.add_argument('--time', type=int, default=None, help='时间步数 (默认 None=全部913)')
    ap.add_argument('--epochs', type=int, default=None, help='元训练轮数 (默认 200)')
    ap.add_argument('--n-bins', type=int, default=5, help='条件化分箱数 (默认5)')
    ap.add_argument('--stride', type=int, default=None, help='滑动窗口 stride (默认20)')
    ap.add_argument('--data-file', type=str, default=None, help='数据文件名 (默认 one_16x16x16_913.mat)')
    ap.add_argument('--n-static', type=int, default=None, help='静态特征维数 (默认 21)')
    ap.add_argument('--model-dir', type=str, default=None, help='检查点目录')
    ap.add_argument('--results-dir', type=str, default=None, help='结果目录')
    ap.add_argument("--data-root", default=None, help="MAT data directory")
    args = ap.parse_args()

    print("[MAML] Temperature prediction (binned conditional) 16x16x16, 913 steps")
    cfg = MAMLConfig()
    if args.data_root is not None: cfg.data_root = os.path.abspath(args.data_root)
    if args.epochs is not None: cfg.num_meta_epochs = args.epochs
    if args.stride is not None: cfg.window_stride = args.stride
    if args.data_file is not None: cfg.data_file = args.data_file
    if args.n_static is not None: cfg.n_static_features = args.n_static
    if args.model_dir is not None: cfg.model_dir = args.model_dir
    if args.results_dir is not None: cfg.results_dir = args.results_dir
    np.random.seed(cfg.random_seed); torch.manual_seed(cfg.random_seed)

    proc = DataProcessor(cfg)
    train_tasks, test_tasks = proc.load(test_split=0.3, n_bins=args.n_bins,
                                        n_samples=args.samples, n_time=args.time)

    if len(train_tasks) == 0:
        print("[ERROR] No training tasks"); return

    trainer = MAML_Trainer(cfg, proc)
    # 从训练任务中划出 20% 作为真正的验证集(不参与元训练), 用于早停, 避免用训练任务自身做验证
    np.random.shuffle(train_tasks)
    n_val = max(1, int(len(train_tasks) * 0.2))
    val_tasks = train_tasks[:n_val]
    meta_train_tasks = train_tasks[n_val:]
    print(f"Meta-train={len(meta_train_tasks)}, Meta-val={len(val_tasks)}, Test={len(test_tasks)}")
    train_losses, val_losses = trainer.train(meta_train_tasks, val_tasks=val_tasks)

    best_model = trainer.load_best_model()

    print("\n===== Test Set Evaluation (MAML 少样本适应) =====")
    rmses, maes, r2s = trainer.evaluate_fewshot(test_tasks)

    avg_rmse = np.mean(rmses); avg_mae = np.mean(maes); avg_r2 = np.nanmean(r2s)
    print(f"\nAverage: RMSE={avg_rmse:.4f}, MAE={avg_mae:.4f}, R2={avg_r2:.4f}")

    os.makedirs(cfg.results_dir, exist_ok=True)
    with open(os.path.join(cfg.results_dir, 'summary.json'), 'w') as f:
        json.dump({'avg_RMSE': float(avg_rmse), 'avg_MAE': float(avg_mae),
                   'avg_R2': float(avg_r2), 'per_task_R2': [float(r) for r in r2s]}, f, indent=2)

    plt.figure(); plt.plot(train_losses, label='Train')
    val_x = [(i+1)*5 for i in range(len(val_losses))]
    plt.plot(val_x, val_losses, 'o-', label='Val'); plt.legend()
    plt.xlabel('Epoch'); plt.ylabel('MSE')
    plt.savefig(os.path.join(cfg.results_dir, 'loss.png')); plt.close()
    print(f"[DONE] Results in {cfg.results_dir}/")


if __name__ == '__main__':
    import sys
    main()
