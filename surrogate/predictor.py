"""三场代理模型推理实现（温度 / 压力压差 / 速度三分量）。

基于 cnn_lstm_model.py 中的网络（TemperatureModel / FiLM / ModelConfig）实现:
  - PressureSurrogateModel : 压差场 Δp 的自回归推理（归一化空间 sign·√+MinMax）；
    绝对压力 p = Δp + p_hydro(z)，静水压系数取各地区配置的 hydro_a / hydro_b；
  - VelocitySurrogateModel : 达西速度三分量（3 通道）自回归推理；
  - CnnLstmSurrogateModel  : 统一入口，加载 model_assets/<地区>/ 资产，提供
    set_operating_conditions / roll_predict_all_grids / predict_wells。

注: 通过 `from .cnn_lstm_model import *` 引入 torch / np / os / logger / REGION_CFG /
HOURS_PER_STEP / SEQUENCE_LENGTH / ModelConfig / TemperatureModel 等符号。
"""
from .cnn_lstm_model import *
from .cnn_lstm_model import logger
from .preprocessor import static_features
from .postprocessor import velocity_direction
from .model_loader import load_weights
class PressureSurrogateModel:
    """压力模型 (注采压差场 Δp) 推理: CNN+LSTM 自回归 rollout, sqrt 反归一化 + 静水压.

    与温度模型同架构 (TemperatureModel), 但:
      - 权重来自对应地区 experiments/<站>/maml_models_*_pressure_film* 的最优 checkpoint（如 ONE: maml_models_pressure_film）
      - 输出「压差场 Δp」(去静水压), 反归一化为符号保留 sqrt 逆 (sign·s²)
      - 完整压力场 p = Δp + p_hydro(z), p_hydro(z) = hydro_a*z + hydro_b
        （系数取自 config/<region>_config.py，例如 ONE: -9630*z + 172100）
    """

    def __init__(self, assets_dir='model_assets', region_cfg=None, max_steps=913):
        """加载压力模型资产与权重（pressure_t0_field / sqrt 端点 / pressure_model_state.pt），并计算静水压背景 p_hydro(z)。"""
        self.device = torch.device('cpu')
        self.max_steps = max_steps
        self.seq = SEQUENCE_LENGTH
        self.region_cfg = region_cfg or REGION_CFG['ONE']

        # 资产加载
        self.t0 = np.load(os.path.join(assets_dir, 'pressure_t0_field.npy')).astype(np.float32)   # (D,H,W) 压差场 Pa
        self.sqrt_min = float(np.load(os.path.join(assets_dir, 'pressure_target_sqrt_min.npy')))
        self.sqrt_max = float(np.load(os.path.join(assets_dir, 'pressure_target_sqrt_max.npy')))
        D, H, W = self.t0.shape
        self.spatial_dims = (D, H, W)

        # 模型加载 (与温度同架构, 静态特征维数随地区)
        self.model = TemperatureModel(ModelConfig(self.region_cfg['n_static'])).to(self.device)
        load_weights(self.model, os.path.join(assets_dir, 'pressure_model_state.pt'))
        self.model.eval()

        # 静水压背景 (D,1,1) 可广播到 (D,H,W), 各地区静水压拟合参数不同
        cfg = self.region_cfg
        zv = np.linspace(cfg['domain_lo'][2], cfg['domain_hi'][2], D)
        self.p_hydro = (cfg['hydro_a'] * zv + cfg['hydro_b']).reshape(D, 1, 1).astype(np.float32)

        # 静态特征复用温度模型的 static_norm (两者 static scaler 一致, 已校验)
        self.static_t = None
        self.cache = None
        self._reset_cache()

    def _reset_cache(self):
        # 前 10 帧用 t=0 压差场复制预热 (同 pressure_rollout.py mode='zero')
        # 注意: 压力模型训练时输入帧也归一化(符号保留 sqrt), cache 存归一化值, 非物理 Pa
        """用 t=0 压差场复制 10 份作为预热历史；cache 中存 sign·√+MinMax 归一化值（非物理 Pa）。"""
        s0 = np.sign(self.t0) * np.sqrt(np.abs(self.t0))
        norm0 = ((s0 - self.sqrt_min) / (self.sqrt_max - self.sqrt_min)).astype(np.float32)
        self.cache = [norm0.copy() for _ in range(self.seq)]

    def set_static_norm(self, static_norm):
        """复用温度模型已归一化的静态特征（维数随地区 n_static），并重置 rollout。"""
        self.static_t = torch.FloatTensor(static_norm[None, :]).to(self.device)
        self._reset_cache()

    def _roll_one_step(self):
        """取最近 10 帧（归一化空间）前向一次，把预测的下一帧归一化值追加到 cache。"""
        x = np.stack(self.cache[-self.seq:])[None, :, None]   # (1,10,1,D,H,W)
        xt = torch.FloatTensor(x.astype(np.float32)).to(self.device)
        t_idx = len(self.cache) - self.seq
        t_seq = torch.arange(t_idx, t_idx + self.seq, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = self.model(xt, self.static_t, t_seq)        # (1,1,D,H,W) 归一化
        self.cache.append(pred[0, 0].cpu().numpy().astype(np.float32))

    def _ensure_step(self, max_step):
        """确保 cache 至少推进到 max_step（钳制到 max_steps-1）。"""
        max_step = min(max_step, self.max_steps - 1)
        while len(self.cache) <= max_step:
            self._roll_one_step()

    def delta_p_at_hours(self, hours):
        """返回 (D,H,W) 压差场 Δp (Pa) 在 hours 时刻的值, 分数步线性插值."""
        step_float = max(0.0, hours) / HOURS_PER_STEP
        step_lo = int(np.floor(step_float))
        step_hi = int(np.ceil(step_float))
        step_lo = min(step_lo, self.max_steps - 1)
        step_hi = min(step_hi, self.max_steps - 1)
        self._ensure_step(step_hi)
        # 先归一化空间插值, 再 sqrt 逆反归一化到物理压差 Pa
        if step_lo == step_hi:
            norm = self.cache[step_lo]
        else:
            frac = step_float - step_lo
            norm = (1.0 - frac) * self.cache[step_lo] + frac * self.cache[step_hi]
        s = norm * (self.sqrt_max - self.sqrt_min) + self.sqrt_min
        return (np.sign(s) * (s ** 2)).astype(np.float32)

    def pressure_at_hours(self, hours):
        """返回 (D,H,W) 完整压力场 p = Δp + 静水压 (Pa)."""
        return self.delta_p_at_hours(hours) + self.p_hydro


class VelocitySurrogateModel:
    """达西速度三分量 (u,v,w) 推理: CNN+LSTM 自回归 rollout, sqrt 反归一化.

    与温度/压力模型同架构 (TemperatureModel), 但:
      - 3 通道输入 + 3 通道输出 (n_input_channels=3, n_output_channels=3)
      - 权重来自对应地区 experiments/<站>/maml_models_*velocity* 的最优 checkpoint（如 ONE: maml_models_velocity_film, DF: maml_models_velocity_df）
      - 输出达西速度三分量 (m/s), 反归一化为符号保留 sqrt 逆 (sign·s²)
      - 单一全局 scaler (三通道共用 velocity_target_sqrt_min/max)
    """

    def __init__(self, assets_dir='model_assets', region_cfg=None, max_steps=913):
        """加载速度模型资产与权重（3 通道输入/输出：velocity_t0_field / sqrt 端点 / velocity_model_state.pt）。"""
        self.device = torch.device('cpu')
        self.max_steps = max_steps
        self.seq = SEQUENCE_LENGTH
        self.region_cfg = region_cfg or REGION_CFG['ONE']

        # 资产加载: t0 速度三分量 (3,D,H,W) m/s
        self.t0 = np.load(os.path.join(assets_dir, 'velocity_t0_field.npy')).astype(np.float32)
        self.sqrt_min = float(np.load(os.path.join(assets_dir, 'velocity_target_sqrt_min.npy')))
        self.sqrt_max = float(np.load(os.path.join(assets_dir, 'velocity_target_sqrt_max.npy')))
        C, D, H, W = self.t0.shape
        self.spatial_dims = (D, H, W)

        # 模型加载 (3 通道输入/输出)
        cfg = ModelConfig(self.region_cfg['n_static'])
        cfg.n_input_channels = C
        cfg.n_output_channels = C
        self.model = TemperatureModel(cfg).to(self.device)
        load_weights(self.model, os.path.join(assets_dir, 'velocity_model_state.pt'))
        self.model.eval()

        self.static_t = None
        self.cache = None
        self._reset_cache()

    def _reset_cache(self):
        # 前 10 帧用 t=0 速度场复制预热; cache 存归一化值, 非物理 m/s
        """用 t=0 速度场复制 10 份作为预热历史；cache 中存 sign·√+MinMax 归一化值（非物理 m/s）。"""
        s0 = np.sign(self.t0) * np.sqrt(np.abs(self.t0))
        norm0 = ((s0 - self.sqrt_min) / (self.sqrt_max - self.sqrt_min)).astype(np.float32)
        self.cache = [norm0.copy() for _ in range(self.seq)]

    def set_static_norm(self, static_norm):
        """复用温度模型已归一化的静态特征, 重置 rollout."""
        self.static_t = torch.FloatTensor(static_norm[None, :]).to(self.device)
        self._reset_cache()

    def _roll_one_step(self):
        """取最近 10 帧速度场（3 通道、归一化空间）前向一次，把预测的下一帧追加到 cache。"""
        x = np.stack(self.cache[-self.seq:])[None]   # (1,10,3,D,H,W)
        xt = torch.FloatTensor(x.astype(np.float32)).to(self.device)
        t_idx = len(self.cache) - self.seq
        t_seq = torch.arange(t_idx, t_idx + self.seq, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = self.model(xt, self.static_t, t_seq)  # (1,3,D,H,W) 归一化
        self.cache.append(pred[0].cpu().numpy().astype(np.float32))

    def _ensure_step(self, max_step):
        """确保 cache 至少推进到 max_step（钳制到 max_steps-1）。"""
        max_step = min(max_step, self.max_steps - 1)
        while len(self.cache) <= max_step:
            self._roll_one_step()

    def velocity_at_hours(self, hours):
        """返回 (3,D,H,W) 达西速度三分量 (m/s) 在 hours 时刻, 分数步线性插值."""
        step_float = max(0.0, hours) / HOURS_PER_STEP
        step_lo = int(np.floor(step_float))
        step_hi = int(np.ceil(step_float))
        step_lo = min(step_lo, self.max_steps - 1)
        step_hi = min(step_hi, self.max_steps - 1)
        self._ensure_step(step_hi)
        # 先归一化空间插值, 再 sqrt 逆反归一化到物理速度 m/s
        if step_lo == step_hi:
            norm = self.cache[step_lo]
        else:
            frac = step_float - step_lo
            norm = (1.0 - frac) * self.cache[step_lo] + frac * self.cache[step_hi]
        s = norm * (self.sqrt_max - self.sqrt_min) + self.sqrt_min
        return (np.sign(s) * (s ** 2)).astype(np.float32)


class CnnLstmSurrogateModel:
    """统一推理入口（温度 + 压力 + 速度）。

    加载 model_assets/<地区>/ 资产、构造 4096 点网格坐标、按请求井工况设置静态特征，
    并提供按小时查询的 rollout 接口（roll_predict_all_grids / predict_wells）。
    三个场模型各自维护自回归 cache：前 10 帧用 t0 复制预热，第 10 步（200 天）才开始真实前向。
    """
    def __init__(self, region_name, well_positions=None, max_steps=913, prop_csv_path=None):
        """加载地区资产（t0 / 归一化端点 / state_dict / 孔渗属性），构造 4096 个网格点，并初始化压力/速度子模型。"""
        self.region_name = region_name
        self.well_positions = well_positions or {}
        self.device = torch.device('cpu')
        self.max_steps = max_steps
        self.seq = SEQUENCE_LENGTH

        cfg = REGION_CFG[region_name]
        self.region_cfg = cfg
        self.n_static = cfg['n_static']
        assets_dir = cfg['assets_dir']

        # 资产加载
        self.t0 = np.load(os.path.join(assets_dir, 't0_field.npy')).astype(np.float32)  # (D,H,W)
        self.static_min = np.load(os.path.join(assets_dir, 'static_min.npy')).astype(np.float32)
        self.static_max = np.load(os.path.join(assets_dir, 'static_max.npy')).astype(np.float32)
        self.target_min = float(np.load(os.path.join(assets_dir, 'target_min.npy')))
        self.target_max = float(np.load(os.path.join(assets_dir, 'target_max.npy')))

        D, H, W = self.t0.shape
        self.spatial_dims = (D, H, W)

        # 模型加载 (静态特征维数随地区: ONE=21, DF=7)
        self.model = TemperatureModel(ModelConfig(self.n_static)).to(self.device)
        load_weights(self.model, os.path.join(assets_dir, 'model_state.pt'))
        self.model.eval()

        # 规则网格坐标 (轴序 D=z, H=y, W=x, C-order 展平)
        lo, hi = cfg['domain_lo'], cfg['domain_hi']
        xv = np.linspace(lo[0], hi[0], W)
        yv = np.linspace(lo[1], hi[1], H)
        zv = np.linspace(lo[2], hi[2], D)
        self.grid_data = []
        for zi in range(D):
            for yi in range(H):
                for xi in range(W):
                    gid = zi * H * W + yi * W + xi
                    self.grid_data.append({
                        'grid_id': gid, 'x': float(xv[xi]), 'y': float(yv[yi]), 'z': float(zv[zi])
                    })
        # 孔隙度/渗透率: 优先加载预插值资产 poro_perm.npz；缺失时若传入 prop_csv_path 则读取 CSV 插值，
        # 否则回退默认值（重构版未随包提供属性 CSV，model_registry 也不传 prop_csv_path，实际只用 npz）
        self._load_properties(prop_csv_path)

        # rollout 状态
        # 默认静态特征取归一化中点(0.5), 避免 set_operating_conditions 前调用出 None;
        # 正常流程 start_prediction 会先调用 set_operating_conditions 覆盖
        self.static_norm = np.full(self.n_static, 0.5, dtype=np.float32)
        self.static_t = torch.FloatTensor(self.static_norm[None, :]).to(self.device)
        self.cache = None                # list[ndarray(D,H,W)] 自回归场, cache[i]=第 i 步(20天)
        self._reset_cache()

        # 压力模型 (压差场 Δp), 与温度模型共用静态特征归一化
        self.pressure_model = PressureSurrogateModel(assets_dir, cfg, max_steps)
        self.pressure_model.set_static_norm(self.static_norm)

        # 速度模型 (达西三分量), 若资产未生成则保持 None (velocity_ms 占位 [0,0,0])
        self.velocity_model = None
        if os.path.exists(os.path.join(assets_dir, 'velocity_model_state.pt')):
            self.velocity_model = VelocitySurrogateModel(assets_dir, cfg, max_steps)
            self.velocity_model.set_static_norm(self.static_norm)

    def _load_properties(self, prop_csv_path):
        """加载孔隙度(%)、渗透率(md)并空间插值到 16^3 规则网格。

        优先级: 资产目录下 poro_perm.npz（4096 点，与 grid_data 同序）→
        prop_csv_path 指定的属性 CSV（需列 X,Y,Z,porosity,permeability）→ 默认 10% / 100 md。
        重构版未提供属性 CSV 且 model_registry 不传 prop_csv_path，实际走 poro_perm.npz。
        """
        asset = os.path.join(self.region_cfg['assets_dir'], 'poro_perm.npz')
        if os.path.exists(asset):
            z = np.load(asset)
            poro, perm = z['poro'], z['perm']
            if len(poro) == len(self.grid_data) and len(perm) == len(self.grid_data):
                self.grid_poro_perm = {g['grid_id']: (float(poro[i]), float(perm[i]))
                                       for i, g in enumerate(self.grid_data)}
                logger.info(f"[{self.region_name}] 加载预插值属性资产 {asset} ({len(self.grid_data)} 点)")
                return
            logger.warning(f"[{self.region_name}] 属性资产点数不匹配 {asset}: {len(poro)} vs {len(self.grid_data)}, 回退插值")

        default_poro = 10.0      # 默认孔隙度 10%
        default_perm = 100.0     # 默认渗透率 100 md
        if not prop_csv_path or not os.path.exists(prop_csv_path):
            logger.warning(f"[{self.region_name}] 属性文件不存在: {prop_csv_path}，使用默认值 porosity={default_poro}% , permeability={default_perm}md")
            self.grid_poro_perm = {g['grid_id']: (default_poro, default_perm) for g in self.grid_data}
            return

        try:
            df_prop = pd.read_csv(prop_csv_path)
            required_cols = ['X', 'Y', 'Z', 'porosity', 'permeability']
            if not all(col in df_prop.columns for col in required_cols):
                raise ValueError(f"属性文件缺少必要列，需要 {required_cols}")

            poro_values = df_prop['porosity'].values.astype(float)
            perm_values = df_prop['permeability'].values.astype(float)
            logger.info(f"[{self.region_name}] 孔隙度原始范围: {np.min(poro_values):.2f}% ~ {np.max(poro_values):.2f}%")
            logger.info(f"[{self.region_name}] 渗透率原始范围: {np.min(perm_values):.2f} ~ {np.max(perm_values):.2f} md")

            prop_coords = df_prop[['X', 'Y', 'Z']].values
            interp_poro = LinearNDInterpolator(prop_coords, poro_values, fill_value=np.nan)
            interp_perm = LinearNDInterpolator(prop_coords, perm_values, fill_value=np.nan)

            grid_coords = np.array([[g['x'], g['y'], g['z']] for g in self.grid_data])
            poro_interp = interp_poro(grid_coords)
            perm_interp = interp_perm(grid_coords)

            self.grid_poro_perm = {}
            matched = 0
            for i, g in enumerate(self.grid_data):
                poro = poro_interp[i]
                perm = perm_interp[i]
                if np.isnan(poro) or np.isnan(perm):
                    poro, perm = default_poro, default_perm
                else:
                    matched += 1
                    poro = max(0.1, min(poro, 40.0))
                    perm = max(0.001, perm)
                self.grid_poro_perm[g['grid_id']] = (float(poro), float(perm))

            logger.info(f"[{self.region_name}] 属性插值完成，成功插值 {matched}/{len(self.grid_data)} 个点，其余使用默认值")

        except Exception as e:
            logger.error(f"[{self.region_name}] 加载或插值属性文件失败: {e}，使用默认值")
            self.grid_poro_perm = {g['grid_id']: (default_poro, default_perm) for g in self.grid_data}

    def _reset_cache(self):
        # 前 10 帧用初始场复制预热 (已验证 t=0..9 ≈ T0)
        """温度 rollout cache 重置为 10 帧 t0 副本（t0 为原始 K）。"""
        self.cache = [self.t0.copy() for _ in range(self.seq)]

    def set_operating_conditions(self, wells_data):
        """根据前端井数据构造地区对应维度的静态特征并归一化, 重置 rollout.

        静态特征 = [T_inj(K), 生产井速率..., 注入井速率...]，维数随地区 n_static:
        ONE=21, DF=7, FS=15, JH=29（速率单位 L/s≈kg/s，请求 m³/s ×1000）。
        """
        self.static_norm = static_features(self.region_cfg, wells_data, self.static_min, self.static_max)
        self.static_t = torch.FloatTensor(self.static_norm[None, :]).to(self.device)
        self._reset_cache()
        # 同步压力模型 (复用同一 static_norm)
        self.pressure_model.set_static_norm(self.static_norm)
        if self.velocity_model is not None:
            self.velocity_model.set_static_norm(self.static_norm)

    def _roll_one_step(self):
        """预测下一帧并追加到 cache (增量自回归)."""
        x = np.stack(self.cache[-self.seq:])[None, :, None]     # (1,10,1,D,H,W)
        xt = torch.FloatTensor(x.astype(np.float32)).to(self.device)
        # 显式时间特征: cache 最后 seq 帧对应的绝对时间步 [len-seq .. len-1]
        t_idx = len(self.cache) - self.seq
        t_seq = torch.arange(t_idx, t_idx + self.seq, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = self.model(xt, self.static_t, t_seq)         # (1,1,D,H,W)
        pred = pred * (self.target_max - self.target_min) + self.target_min
        self.cache.append(pred[0, 0].cpu().numpy().astype(np.float32))

    def _ensure_step(self, max_step):
        """确保温度 cache 至少推进到 max_step（钳制到 max_steps-1）。"""
        max_step = min(max_step, self.max_steps - 1)
        while len(self.cache) <= max_step:
            self._roll_one_step()

    def field_at_hours(self, hours):
        """返回 (D,H,W) 温度场(K)在 hours 时刻的值, 分数步线性插值."""
        step_float = max(0.0, hours) / HOURS_PER_STEP
        step_lo = int(np.floor(step_float))
        step_hi = int(np.ceil(step_float))
        # 边界 clamp: 请求时间超过模型最大步时, 钳到最后一帧, 避免 cache 越界
        step_lo = min(step_lo, self.max_steps - 1)
        step_hi = min(step_hi, self.max_steps - 1)
        self._ensure_step(step_hi)
        if step_lo == step_hi:
            return self.cache[step_lo]
        frac = step_float - step_lo
        return (1.0 - frac) * self.cache[step_lo] + frac * self.cache[step_hi]

    @staticmethod
    def _normalize_velocity_direction(v_field):
        """达西速度 (3,D,H,W) m/s → 单位方向向量 (只表流向, 模长=1; 近零速度→[0,0,0]).

        单位无量纲 (方向余弦), 故 API unit.velocity = "1".
        """
        return velocity_direction(v_field)

    def roll_predict_all_grids(self, hours):
        """返回 4096 个网格点的预测场列表（dict 字段: grid_id; temperature_C 温度 ℃ = K-273.15; pressure_Pa 绝对压力 Pa; velocity_ms 单位方向向量, 模=1 无量纲）。"""
        field = self.field_at_hours(hours)                            # (D,H,W) 温度 K
        p_field = self.pressure_model.pressure_at_hours(hours)        # (D,H,W) 压力 Pa
        if self.velocity_model is not None:
            v_field = self.velocity_model.velocity_at_hours(hours)    # (3,D,H,W) 速度 m/s
            v_field = self._normalize_velocity_direction(v_field)     # → 单位方向向量 (只表流向)
        else:
            v_field = None
        D, H, W = field.shape
        preds = []
        for g in self.grid_data:
            gid = g['grid_id']
            zi = gid // (H * W)
            yi = (gid // W) % H
            xi = gid % W
            if v_field is not None:
                vel = [float(v_field[0, zi, yi, xi]),
                       float(v_field[1, zi, yi, xi]),
                       float(v_field[2, zi, yi, xi])]
            else:
                vel = [0.0, 0.0, 0.0]
            preds.append({
                'grid_id': gid,
                'temperature_C': float(field[zi, yi, xi] - 273.15),
                'pressure_Pa': float(p_field[zi, yi, xi]),            # 压力模型输出 (Δp + 静水压)
                'velocity_ms': vel,
            })
        return preds

    def predict_wells(self, wells, hours=0):
        """找每口井最近的 16^3 网格点, 返回井温(K)与井底压力(Pa)."""
        field = self.field_at_hours(hours)                            # (D,H,W) 温度 K
        p_field = self.pressure_model.pressure_at_hours(hours)        # (D,H,W) 压力 Pa
        D, H, W = field.shape
        # 预计算网格坐标数组用于最近邻
        if not hasattr(self, '_grid_xyz'):
            self._grid_xyz = np.array([[g['x'], g['y'], g['z']] for g in self.grid_data])
        res = []
        for w in wells:
            wid = w['well_index']
            typ = w.get('type', 'production')
            pos = self.well_positions.get(wid, {'x': 0.0, 'y': 0.0, 'z': 0.0})
            x, y, z = pos['x'], pos['y'], pos.get('z', 0.0)
            dist = ((self._grid_xyz - np.array([x, y, z])) ** 2).sum(axis=1)
            gid = int(np.argmin(dist))
            zi = gid // (H * W); yi = (gid // W) % H; xi = gid % W
            if typ == 'production':
                T = float(field[zi, yi, xi])
            else:
                T = float(w.get('initial_temperature', 20.0)) + 273.15
            res.append([wid, round(T, 3), round(float(p_field[zi, yi, xi]), 2)])
        return res
