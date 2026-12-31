"""预测相关 API 路由（/api/start_prediction、/api/stop_prediction、/api/switch_region、
/api/get_wells/<region>、/api/stream_raw_data、/api/stream_raw_data_v2）。

除 SSE 外均返回 JSON；错误格式为 {"status": "error", "message": ...}。
"""
from flask import Blueprint, request, jsonify, Response, current_app
from config.regions import REGIONS_CONFIG, well_type
from api.schemas import validate_prediction_request
import logging, traceback

logger = logging.getLogger(__name__)
bp = Blueprint("prediction", __name__)


def system():
    """取当前 Flask 应用绑定的 PredictionSystem（随 app 隔离，便于测试）。"""
    return current_app.extensions["prediction"]


@bp.route('/api/start_prediction', methods=['POST'])
def start_prediction():
    """启动预测。

    请求体由 api/schemas.validate_prediction_request 做纯函数校验
    （wells / interval_hours / termination_count / region）。
    路由层再做以下校验，失败均返回 400:
      1. 目标地区必须存在（region 缺省为当前地区）；
      2. 每口井必须属于目标地区的井位表；
      3. 井名不能重复；
      4. 井类型须与该地区模型井序一致（well_type），且速率不能为负。
    成功返回 200 {"status": "success", "message": "预测启动，步长X小时"}；异常返回 500。
    """
    data = request.get_json(silent=True)
    parsed, err = validate_prediction_request(data)     # 纯函数校验（字段类型/范围）
    if err:
        return jsonify({"status": "error", "message": err}), 400

    region = parsed['region']
    target_region = region if region else system().current_region
    if target_region not in REGIONS_CONFIG:
        return jsonify({"status": "error", "message": f"地区 {target_region} 不存在"}), 400

    # 井名存在性校验 (依据目标地区的井位表)
    known_wells = set(REGIONS_CONFIG[target_region]['wells'].keys())
    for w in parsed['wells']:
        if w['well_index'] not in known_wells:
            return jsonify({"status": "error",
                            "message": f"井 {w['well_index']} 不在地区 {target_region} 中"}), 400

    # 重复井名校验
    if len({w['well_index'] for w in parsed['wells']}) != len(parsed['wells']):
        return jsonify(status='error',message='重复井名'),400
    # 井类型必须与地区模型井序映射结果一致（如 ONE 的 XDC5 映射为 DC5 后为生产井），速率不可为负
    for w in parsed['wells']:
        if well_type(target_region,w['well_index']) != w['type'] or w['rate']<0:
            return jsonify(status='error',message='井类型或流量错误'),400
    try:
        success, msg = system().start_prediction(
            parsed['wells'], parsed['interval_hours'], parsed['termination_count'], region)
        if not success:
            return jsonify({"status": "error", "message": msg}), 400
        return jsonify({"status": "success",
                        "message": f"预测启动，步长{parsed['interval_hours']}小时"})
    except Exception as e:
        logger.error(f"启动失败: {traceback.format_exc()}")
        return jsonify({"status": "error", "message": str(e)}), 500


@bp.route('/api/stop_prediction', methods=['POST'])
def stop_prediction():
    """停止当前预测任务（只停预测线程，不停服务）。"""
    system().stop_prediction()
    return jsonify({"status": "success", "message": "已停止"})


@bp.route('/api/switch_region', methods=['POST'])
def switch_region():
    """切换当前地区；请求体 {"region": "DF"}。会停止正在运行的预测并清空事件队列。"""
    data = request.get_json(silent=True)
    region = data.get('region') if isinstance(data, dict) else None
    if not region:
        return jsonify({"status": "error", "message": "缺少 region"}), 400
    ok, msg = system().switch_region(region)
    if ok:
        return jsonify({"status": "success", "message": msg, "current_region": system().current_region})
    else:
        return jsonify({"status": "error", "message": msg}), 400


@bp.route('/api/get_wells/<region>', methods=['GET'])
def get_wells(region):
    """返回地区的井列表 [{well_index, type}]；type 由 well_type() 按模型井序判定。"""
    if region not in REGIONS_CONFIG:
        return jsonify({"status": "error", "message": "地区不存在"}), 404
    wells_dict = REGIONS_CONFIG[region]["wells"]
    wells_list = []
    for name in wells_dict.keys():
        wtype = well_type(region,name)
        wells_list.append({"well_index": name, "type": wtype})
    return jsonify({"status": "success", "wells": wells_list})


@bp.route('/api/stream_raw_data')
def stream():
    """SSE 实时数据流（v1 格式，前端页面使用）。"""
    return Response(system().generate_event_stream(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "Connection": "keep-alive"})


@bp.route('/api/stream_raw_data_v2')
def stream_v2():
    """SSE 实时数据流（v2 格式：grid_fields 对象数组）。"""
    return Response(system().generate_event_stream_v2(),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "Connection": "keep-alive"})
