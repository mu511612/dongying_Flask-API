"""FS 地区配置（7 生产井（pump8~pump14）+ 7 注入井（pump1~pump7），15 维静态特征）。

CONFIG 字段:
  domain_lo / domain_hi : 16³ 规则网格的物理范围 [x, y, z]（m；z 向下为负）
  n_static              : 静态特征维数 = 1(T_inj) + 生产井数 + 注入井数
  prod_order / inj_order: 静态特征中生产井/注入井的顺序（模型井名，与 COMSOL 井定义一致）
  frontend_to_model     : 前端井名 -> 模型井名 的显式映射（未列出的井名用 well_prefix 拼接）
  well_prefix           : 模型井名前缀（ONE/FS 为空；DF/JH 为 "pump_"）
  hydro_a (Pa/m) / hydro_b (Pa) : 静水压拟合系数，p_hydro(z) = hydro_a*z + hydro_b（Pa）
  assets_dir            : 推理资产目录（下方统一覆盖为 ROOT/model_assets/FS 绝对路径）
WELLS: 前端井名 -> 井口坐标 {x, y, z}（m），用于 predict_wells 的最近网格点匹配。
"""
import numpy as np
from .settings import ROOT
CONFIG = {
        "domain_lo": np.array([4151200.0, 641500.0, -2650.0], dtype=np.float64),
        "domain_hi": np.array([4152800.0, 643500.0, 0.0], dtype=np.float64),
        "n_static": 15,
        "prod_order": ['pump8', 'pump9', 'pump10', 'pump11', 'pump12', 'pump13', 'pump14'],
        "inj_order": ['pump1', 'pump2', 'pump3', 'pump4', 'pump5', 'pump6', 'pump7'],
        "frontend_to_model": {
            'XSC3': 'pump8', 'XDC2': 'pump9', 'XDC1': 'pump10', 'XDC4': 'pump11',
            'XSC7': 'pump12', 'XDC6': 'pump13', 'XDC5': 'pump14',
            'XDG1': 'pump1', 'XDG2': 'pump2', 'XDG4': 'pump3', 'XDG5': 'pump4',
            'XDG6': 'pump5', 'XSG3': 'pump6', 'XSG7': 'pump7',
        },
        "well_prefix": "",
        "hydro_a": -9634.0,
        "hydro_b": 185900.0,
        "assets_dir": "model_assets/fs",
    }
CONFIG["assets_dir"] = str(ROOT / "model_assets" / "FS")   # 覆盖为项目内绝对路径（资产统一在 model_assets/FS/）
WELLS = {
    "XDG2": {"x": 4152225.825, "y": 642400.673, "z": -1941.385},
    "XDG1": {"x": 4152134.320, "y": 642777.097, "z": -1948.863},
    "XSG3": {"x": 4152210.094, "y": 642568.134, "z": -2496.452},
    "XDG4": {"x": 4151925.860, "y": 642123.169, "z": -1976.982},
    "XDG6": {"x": 4151530.776, "y": 643284.171, "z": -1938.074},
    "XDG5": {"x": 4151744.133, "y": 641603.439, "z": -2032.442},
    "XSG7": {"x": 4151803.261, "y": 642318.501, "z": -2379.601},
    "XSC3": {"x": 4151462.921, "y": 642536.223, "z": -2499.792},
    "XDC2": {"x": 4152489.991, "y": 642697.147, "z": -1951.244},
    "XDC1": {"x": 4151718.343, "y": 642925.686, "z": -1937.814},
    "XDC4": {"x": 4150958.554, "y": 643450.581, "z": -1624.176},
    "XSC7": {"x": 4151830.965, "y": 642725.428, "z": -2384.889},
    "XDC6": {"x": 4151808.143, "y": 642530.930, "z": -1930.371},
    "XDC5": {"x": 4152092.460, "y": 641766.808, "z": -2037.479},
}
