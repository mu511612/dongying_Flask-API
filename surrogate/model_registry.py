"""地区模型注册与加载入口。

load_region(region) 按地区名构造 CnnLstmSurrogateModel（前端井位表取自 config.regions）。
注意: 此处不传 prop_csv_path，孔隙度/渗透率完全依赖资产目录下的 poro_perm.npz；
该文件缺失时会回退为默认值 porosity=10% / permeability=100 md。
"""
from config.regions import REGIONS_CONFIG
from .predictor import CnnLstmSurrogateModel


def load_region(region):
    """加载指定地区（ONE/DF/FS/JH）的推理模型（温度 + 压力 + 速度）。"""
    return CnnLstmSurrogateModel(region, REGIONS_CONFIG[region]["wells"])
