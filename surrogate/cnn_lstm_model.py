"""surrogate/cnn_lstm_model.py — CNN+LSTM 代理模型网络结构 (16³ 规则网格, 温度/压力/速度三场共用)

本模块只定义网络结构与超参数，不含推理流程（推理见 surrogate/predictor.py）:
  - ModelConfig      : 网络与时间编码超参数（16×16×16 网格、历史长度 10、年周期 18.25 步等）
  - FiLM             : 用 static embedding 生成逐通道 scale/shift 调制编码器特征
  - TemperatureModel : 3 层 3D CNN 编码器 + FiLM + 2 层 LSTM + 3 层转置卷积解码器；
                       输入 (B, T, C_in, 16, 16, 16) → 输出 (B, C_out, 16, 16, 16) 归一化场
                       - 温度 / 压力模型: C_in = C_out = 1
                       - 速度模型: C_in = C_out = 3（由 predictor 按需改写 cfg）

说明:
  - 网络与训练脚本 training/model2.py 中的 TemperatureModel 结构完全一致，可直接加载
    其 state_dict；
  - 地区配置 REGION_CFG 来自 config.regions（ONE/DF/FS/JH），模型资产位于
    model_assets/<地区>/。
"""
import os
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

logger = logging.getLogger(__name__)

# 地区配置（域边界 / 静态特征维数 / 井顺序 / 静水压系数 / 资产目录）
# 放在此处导入是为了让 `from .cnn_lstm_model import *`（predictor.py）一并获得 REGION_CFG。
from config.regions import REGION_CFG
HOURS_PER_STEP = 480.0   # 每个模型步 20 天 (913 步 ≈ 50 年)
SEQUENCE_LENGTH = 10     # 自回归输入的历史帧数
N_STATIC_DEFAULT = 21    # 默认静态特征维数（ONE）


class ModelConfig:
    """网络/时间编码超参数集合（n_static_features 由地区决定）。"""

    spatial_dims = (16, 16, 16)  # 规则网格 (D=z, H=y, W=x)
    sequence_length = SEQUENCE_LENGTH
    n_output_channels = 1         # 速度模型在 predictor 中改为 3
    n_input_channels = 1          # 速度模型在 predictor 中改为 3
    time_feat_dim = 6             # [t_n, sinφ, cosφ, is_pump, sin2φ, cos2φ]
    period_step = 18.25           # 1 年 = 365 天 / 20 天 = 18.25 步
    pump_step = 133.0 / 20.0      # 注采期 133 天 = 6.65 步
    n_time = 913                  # 总时间步数 (0..912)
    static_emb_dim = 128          # 静态工况嵌入维数
    enc_dim = 64 * 8              # 编码器每帧输出 64×2×2×2 = 512 维
    lstm_hidden_size = 64
    decoder_latent_size = 2       # 解码器潜变量空间尺寸 (2×2×2)
    decoder_latent_ch = 8         # 解码器潜变量通道数
    dropout_rate = 0.1

    def __init__(self, n_static_features=N_STATIC_DEFAULT):
        """设置静态特征维度 n_static_features（默认 N_STATIC_DEFAULT；其余结构超参数为类属性默认值）。"""
        self.n_static_features = n_static_features


class FiLM(nn.Module):
    """FiLM 特征线性调制: static embedding 生成 scale/shift 逐通道调制 encoder 特征."""

    def __init__(self, emb_dim, n_ch):
        """scale/shift 两个线性层（emb_dim→n_ch），生成逐通道 γ/β。"""
        super().__init__()
        self.scale = nn.Linear(emb_dim, n_ch)   # γ
        self.shift = nn.Linear(emb_dim, n_ch)   # β

    def forward(self, x, emb):
        """x: (B, C, D, H, W) 特征图; emb: (B, emb_dim) 静态嵌入 → x*(1+γ)+β（γ/β 按通道广播）。"""
        gamma = self.scale(emb).view(emb.size(0), -1, 1, 1, 1)
        beta = self.shift(emb).view(emb.size(0), -1, 1, 1, 1)
        return x * (1.0 + gamma) + beta


class TemperatureModel(nn.Module):
    """CNN+LSTM 编解码网络（三场共用；与训练脚本 model2.py 的 TemperatureModel 完全一致）。"""

    def __init__(self, config):
        """按 config 构建 CNN 编码器、静态嵌入、FiLM、LSTM 与反卷积解码器。"""
        super().__init__()
        self.config = config
        # 编码器: 16³ → 8³ → 4³ → 2³ (每层 Conv3d + GroupNorm + FiLM + ReLU + MaxPool)
        self.conv1 = nn.Conv3d(config.n_input_channels, 16, 3, padding=1)
        self.gn1 = nn.GroupNorm(4, 16)
        self.conv2 = nn.Conv3d(16, 32, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, 32)
        self.conv3 = nn.Conv3d(32, 64, 3, padding=1)
        self.gn3 = nn.GroupNorm(16, 64)
        self.pool = nn.MaxPool3d(2)
        self.avgpool = nn.AdaptiveAvgPool3d((2, 2, 2))
        self.enc_dim = 64 * 8
        # 静态工况编码: n_static → 128 → 128
        self.static_emb_dim = 128
        self.static_enc = nn.Sequential(
            nn.Linear(config.n_static_features, 128), nn.ReLU(), nn.Dropout(config.dropout_rate),
            nn.Linear(128, self.static_emb_dim)
        )
        self.film1 = FiLM(self.static_emb_dim, 16)
        self.film2 = FiLM(self.static_emb_dim, 32)
        self.film3 = FiLM(self.static_emb_dim, 64)
        # 序列模型: 每帧特征 512 + 静态嵌入 128 + 时间特征 6 = 646 维输入，2 层 LSTM
        self.lstm = nn.LSTM(self.enc_dim + self.static_emb_dim + config.time_feat_dim,
                            config.lstm_hidden_size, 2, batch_first=True, dropout=config.dropout_rate)
        # 解码器: LSTM 末帧 (64) → 潜变量 (8×2×2×2) → 三层转置卷积 → 16³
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
        """6 维时间特征: [t/912, sin φ, cos φ, is_pump, sin 2φ, cos 2φ], φ = 2π·t/18.25。"""
        cfg = self.config
        tf = t.float()
        tn = tf / (cfg.n_time - 1)                     # 归一化绝对时间
        ph = 2.0 * np.pi * tf / cfg.period_step        # 年周期相位
        is_pump = ((tf % cfg.period_step) < cfg.pump_step).float()   # 是否处于 133 天注采期
        feat = torch.stack([tn, torch.sin(ph), torch.cos(ph), is_pump,
                            torch.sin(2 * ph), torch.cos(2 * ph)], dim=-1)
        return feat

    def encode_frame(self, x, s_emb):
        """单帧编码: x (B, C_in, 16, 16, 16) → (B, 512)；s_emb (B, 128) 经 FiLM 调制。"""
        h = self.conv1(x); h = self.gn1(h); h = self.film1(h, s_emb); h = F.relu(h); h = self.pool(h)
        h = self.conv2(h); h = self.gn2(h); h = self.film2(h, s_emb); h = F.relu(h); h = self.pool(h)
        h = self.conv3(h); h = self.gn3(h); h = self.film3(h, s_emb); h = F.relu(h); h = self.pool(h)
        h = self.avgpool(h)
        return h.view(h.size(0), -1)

    def forward(self, x, s, t=None):
        """前向传播。

        x: (B, T, C_in, 16, 16, 16) 历史场序列；s: (B, n_static) 归一化静态工况；
        t: (B, T) 各帧对应的绝对时间步（None 时时间特征置 0）。
        返回: (B, C_out, 16, 16, 16) 下一帧的归一化预测场。
        """
        B, T = x.shape[0], x.shape[1]
        L = self.config.decoder_latent_size
        s_emb = self.static_enc(s)                      # (B, 128)
        feats = []
        for i in range(T):
            feats.append(self.encode_frame(x[:, i], s_emb))
        feats = torch.stack(feats, dim=1)               # (B, T, 512)
        s_seq = s_emb.unsqueeze(1).expand(-1, T, -1)    # 静态嵌入复制到每一帧
        if t is not None:
            t_feat = self.time_features(t)              # (B, T, 6)
        else:
            t_feat = torch.zeros(B, T, self.config.time_feat_dim, device=x.device)
        combined = torch.cat([feats, s_seq, t_feat], dim=-1)   # (B, T, 646)
        out, _ = self.lstm(combined)                    # (B, T, 64)
        out = out[:, -1]                                # 取最后一帧隐状态
        latent = self.decoder_proj(out)                 # (B, 64)
        latent = latent.view(B, self.config.decoder_latent_ch, L, L, L)
        return self.decoder_conv(latent)                # (B, C_out, 16, 16, 16)
