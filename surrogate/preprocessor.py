"""静态工况特征构造（推理前处理）。

static_features(cfg, wells_data, static_min, static_max) -> np.ndarray (n_static,) float32
  - 向量顺序: [T_inj(K), 生产井速率..., 注入井速率...]
  - T_inj 取请求中所有注入井 initial_temperature(℃) 的平均值 + 273.15（无注入井时默认 20℃）
  - 请求速率单位 m³/s，×1000 换算为 L/s（≈kg/s），与训练数据 static_features 口径一致
  - 井名先按 cfg['frontend_to_model'] / cfg['well_prefix'] 映射为模型井名；
    未匹配 prod_order/inj_order 的井被忽略，类型不匹配时不写入
  - 结果按 static_min/static_max 做逐维 MinMax 归一化到 [0, 1]（range < 1e-8 时按 1 处理）
"""
import numpy as np


def static_features(cfg, wells_data, static_min, static_max):
    """构造并归一化静态工况向量：顺序 [T_inj(K), 生产井速率…, 注入井速率…]（请求 m³/s×1000→L/s，注入温度 ℃+273.15→K），返回 float32 (n_static,)。"""
    n_prod = len(cfg['prod_order'])
    n_inj = len(cfg['inj_order'])
    prod_rates = np.zeros(n_prod, dtype=np.float32)   # L/s 或 kg/s
    inj_rates = np.zeros(n_inj, dtype=np.float32)
    inj_temps = []                                    # ℃

    prod_map = {name: i for i, name in enumerate(cfg['prod_order'])}
    inj_map = {name: i for i, name in enumerate(cfg['inj_order'])}

    for w in wells_data:
        name = w.get('well_index', '')
        model_name = cfg['frontend_to_model'].get(name, cfg['well_prefix'] + name)
        typ = w.get('type', 'production')
        rate = float(w.get('rate', 0.0))          # m³/s → L/s(≈kg/s) (×1000)
        rate_ls = rate * 1000.0
        if model_name in prod_map and typ == 'production':
            prod_rates[prod_map[model_name]] = rate_ls
        elif model_name in inj_map and typ == 'injection':
            inj_rates[inj_map[model_name]] = rate_ls
            inj_temps.append(float(w.get('initial_temperature', 20.0)))

    t_inj_C = float(np.mean(inj_temps)) if inj_temps else 20.0   # 多注入井取平均；无注入井默认 20℃
    static = np.zeros(cfg["n_static"], dtype=np.float32)
    static[0] = t_inj_C + 273.15          # 第 0 维: 注入温度 K
    static[1:1 + n_prod] = prod_rates     # 生产井速率
    static[1 + n_prod:1 + n_prod + n_inj] = inj_rates   # 注入井速率

    rng = static_max - static_min
    rng = np.where(rng < 1e-8, 1.0, rng)  # 退化维度避免除零
    result = ((static - static_min) / rng).astype(np.float32)
    return result
