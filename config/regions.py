"""地区配置汇总。

- REGION_CFG      : 地区名 -> 完整配置字典（域边界、n_static、井序、静水压系数、资产目录等），
                    由 one_config / df_config / fs_config / jh_config 提供；
- REGIONS_CONFIG  : 地区名 -> {"wells": 前端井位表（井名 -> {x,y,z}，m）}，
                    供 API 井名/类型校验与 predict_wells 最近邻匹配使用；
- well_type()     : 把前端井名按 frontend_to_model / well_prefix 映射为模型井名后，
                    判断属于 prod_order（production）还是 inj_order（injection），否则 None。
"""
from . import one_config as ONE
from . import df_config as DF
from . import fs_config as FS
from . import jh_config as JH
REGION_CFG = {m.__name__.split(".")[-1].split("_")[0].upper(): m.CONFIG for m in (ONE,DF,FS,JH)}
REGIONS_CONFIG = {r: {"wells": m.WELLS} for r,m in [("ONE",ONE),("DF",DF),("FS",FS),("JH",JH)]}
def well_type(region, name):
    """把前端井名经 frontend_to_model / well_prefix 映射为模型井名，返回 'production' 或 'injection'；无法映射返回 None。"""
    c=REGION_CFG[region]; mapped=c["frontend_to_model"].get(name,c["well_prefix"]+name)
    return "production" if mapped in c["prod_order"] else "injection" if mapped in c["inj_order"] else None
