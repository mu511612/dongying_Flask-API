# -*- coding: utf-8 -*-
"""api/schemas.py — POST /api/start_prediction 请求体参数校验 (纯函数, 无模型依赖)

返回 (parsed, error):
  - parsed: 通过校验并归一化后的参数 dict（wells 规整为 {'well_index','type','rate'[,'initial_temperature']}）
  - error : 校验失败时的错误信息（此时 parsed 为 None）

校验内容:
  1. 请求体必须是 JSON 对象
  2. wells 必须存在且为非空数组；每口井必须是对象
  3. well_index 必须是非空字符串；type 只能是 production / injection（缺省 production）
  4. 数值字段必须为有限数字（_is_number 排除 bool 并检查 math.isfinite）：
     rate 缺省 0.0（m³/s）；注入井 initial_temperature 缺省 20.0（℃）
  5. 至少包含一口生产井和一口注入井
  6. interval_hours 为数字，缺省 24；< 1 时钳制为 24.0
  7. termination_count 为 None（不限制）或正整数
  8. region 为 None 或字符串（地区存在性、井名存在性/类型、重复井名、负流量由 routes/prediction.py 校验）
"""
import math


def _is_number(v):
    """是否为数字 (排除 bool, 因为 bool 是 int 子类)."""
    return (not isinstance(v, bool)) and isinstance(v, (int, float)) and math.isfinite(v)


def validate_prediction_request(data):
    """校验 /api/start_prediction 的 JSON body.

    参数:
        data: request.get_json(silent=True) 的结果 (可能为 None / dict / 其他类型)

    返回:
        (parsed, error) 二元组, 任一为 None 时另一为有效值.
    """
    if not isinstance(data, dict):
        return None, "请求体必须是 JSON 对象"

    if 'wells' not in data:
        return None, "缺少 wells 参数"

    wells = data['wells']
    if not isinstance(wells, list) or len(wells) == 0:
        return None, "wells 必须是非空数组"

    norm_wells = []
    n_prod = 0
    n_inj = 0
    for i, w in enumerate(wells):
        if not isinstance(w, dict):
            return None, f"wells[{i}] 必须是对象"

        wid = w.get('well_index')
        if not isinstance(wid, str) or not wid.strip():
            return None, f"wells[{i}] 缺少有效的 well_index"

        typ = w.get('type', 'production')
        if typ not in ('production', 'injection'):
            return None, f"井 {wid} 的 type 非法: {typ!r} (应为 production/injection)"

        # rate: m³/s, 必须是数字 (缺省 0.0)
        rate = w.get('rate', 0.0)
        if not _is_number(rate):
            return None, f"井 {wid} 的 rate 必须是数字"
        rate = float(rate)

        nw = {'well_index': wid, 'type': typ, 'rate': rate}

        # 注入井需要初始注入温度 (缺省 20.0 ℃)
        if typ == 'injection':
            it = w.get('initial_temperature', 20.0)
            if not _is_number(it):
                return None, f"井 {wid} 的 initial_temperature 必须是数字"
            nw['initial_temperature'] = float(it)

        norm_wells.append(nw)
        if typ == 'production':
            n_prod += 1
        else:
            n_inj += 1

    if n_prod == 0 or n_inj == 0:
        return None, "必须至少包含一口生产井和一口注入井"

    # interval_hours: 数字 (缺省 24; < 1 时钳制为 24)
    interval = data.get('interval_hours', 24)
    if not _is_number(interval):
        return None, "interval_hours 必须是数字"
    interval = float(interval)
    if interval < 1:
        interval = 24.0

    # termination_count: 正整数 (缺省 None = 无限, 由前端 stop 控制)
    termination = data.get('termination_count')
    if termination is not None:
        if not _is_number(termination):
            return None, "termination_count 必须是正整数"
        if float(termination) < 1 or float(termination) != int(termination):
            return None, "termination_count 必须是正整数"
        termination = int(termination)

    region = data.get('region')
    if region is not None and not isinstance(region, str):
        return None, "region 必须是字符串"

    return {
        'wells': norm_wells,
        'interval_hours': interval,
        'termination_count': termination,
        'region': region,
    }, None
