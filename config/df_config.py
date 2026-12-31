"""DF 地区配置（3 生产井 + 3 注入井，7 维静态特征）。

CONFIG 字段:
  domain_lo / domain_hi : 16³ 规则网格的物理范围 [x, y, z]（m；z 向下为负）
  n_static              : 静态特征维数 = 1(T_inj) + 生产井数 + 注入井数
  prod_order / inj_order: 静态特征中生产井/注入井的顺序（模型井名，与 COMSOL 井定义一致）
  frontend_to_model     : 前端井名 -> 模型井名 的显式映射（未列出的井名用 well_prefix 拼接）
  well_prefix           : 模型井名前缀（ONE/FS 为空；DF/JH 为 "pump_"）
  hydro_a (Pa/m) / hydro_b (Pa) : 静水压拟合系数，p_hydro(z) = hydro_a*z + hydro_b（Pa）
  assets_dir            : 推理资产目录（下方统一覆盖为 ROOT/model_assets/DF 绝对路径）
WELLS: 前端井名 -> 井口坐标 {x, y, z}（m），用于 predict_wells 的最近网格点匹配。
"""
import numpy as np
from .settings import ROOT
CONFIG = {
        "domain_lo": np.array([4151600.0, 643000.0, -2100.0], dtype=np.float64),
        "domain_hi": np.array([4152500.0, 644800.0, 0.0], dtype=np.float64),
        "n_static": 7,
        "prod_order": ['pump_XDC1', 'pump_XDC3', 'pump_XDC4'],
        "inj_order": ['pump_XDG1', 'pump_XDG3', 'pump_XDG4'],
        "frontend_to_model": {},
        "well_prefix": "pump_",
        "hydro_a": -9808.0,
        "hydro_b": 88760.0,
        "assets_dir": "model_assets/df",
    }
CONFIG["assets_dir"] = str(ROOT / "model_assets" / "DF")   # 覆盖为项目内绝对路径（资产统一在 model_assets/DF/）
WELLS = {
    "XDC4": {"x": 4151803.602, "y": 644477.863, "z": -1921.926},
    "XDG3": {"x": 4151844.153, "y": 644074.223, "z": -1930.745},
    "XDC3": {"x": 4151854.332, "y": 643664.286, "z": -1934.936},
    "XDC1": {"x": 4152266.587, "y": 643689.093, "z": -1991.231},
    "XDG4": {"x": 4151947.878, "y": 643353.161, "z": -1909.622},
    "XDG1": {"x": 4152263.098, "y": 643111.229, "z": -1975.5},
}
