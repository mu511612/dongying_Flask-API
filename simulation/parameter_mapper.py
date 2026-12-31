"""参数顺序映射辅助（离线；当前无调用方）。

ordered_parameters(region, temperature_K, rates) 按 [T_inj, prod_order..., inj_order...]
返回参数列表（与训练数据静态特征顺序一致）。
"""
from config.regions import REGION_CFG
def ordered_parameters(region,temperature_K,rates):
    """按 [T_inj, prod_order…, inj_order…] 顺序返回参数列表（当前无调用方）。"""
    c=REGION_CFG[region]; names=c["prod_order"]+c["inj_order"]
    return [temperature_K]+[rates[n] for n in names]
