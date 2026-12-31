"""系统监控路由: /api/health（健康检查 + 系统状态 + 资源占用）与 /api/metrics（Prometheus 文本）。"""
import psutil
from datetime import datetime
from flask import Blueprint, jsonify, Response
from .prediction import system

bp = Blueprint("system", __name__)


def get_resources():
    """采集 CPU / 内存 / 磁盘占用（磁盘为当前进程所在盘的根路径）。"""
    cpu = psutil.cpu_percent(interval=0.1)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage('/')
    return {
        "cpu_percent": cpu,
        "memory_percent": mem.percent,
        "memory_used_gb": round(mem.used / (1024**3), 2),
        "memory_total_gb": round(mem.total / (1024**3), 2),
        "disk_percent": disk.percent,
        "disk_free_gb": round(disk.free / (1024**3), 2)
    }


@bp.route('/api/health')
def health():
    """健康检查：返回 status=healthy、时间戳、预测系统状态与资源占用；异常返回 500。"""
    try:
        status = system().get_status()
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "unhealthy", "error": f"get_status failed: {str(e)}"}), 500

    try:
        resources = get_resources()
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "unhealthy", "error": f"get_resources failed: {str(e)}"}), 500

    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "system": status,
        "resources": resources
    })


@bp.route('/api/metrics')
def metrics():
    """Prometheus 文本格式指标：cpu_usage / memory_usage / prediction_active / data_points_count。"""
    res = get_resources()
    status = system().get_status()
    lines = [
        f"cpu_usage {res['cpu_percent']}",
        f"memory_usage {res['memory_percent']}",
        f"prediction_active {1 if status['prediction_active'] else 0}",
        f"data_points_count {status['data_points_count']}"
    ]
    return Response("\n".join(lines), mimetype="text/plain")
