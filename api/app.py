"""Flask 应用工厂。

create_app() 完成两件事:
  1. 在 app.extensions["prediction"] 中初始化 PredictionSystem（启动时加载
     ONE/DF/FS/JH 四个地区的代理模型与资产，约需数秒）；
  2. 注册蓝图 routes/prediction.py（预测接口 + SSE）与 routes/system.py
     （/api/health、/api/metrics）。

在线服务只提供代理模型预测，不含 COMSOL 数值模拟接口（原 /api/simulation、
/api/tasks/* 已移除）；静态资源只通过 "/" 暴露 frontend/index.html。
"""
from flask import Flask, send_from_directory
from config.settings import ROOT
from .task_manager import PredictionSystem
from .routes import prediction, system


def create_app():
    """构建并返回 Flask 应用实例（测试中可用 app.test_client() 调用）。"""
    app = Flask(__name__, static_folder=None)          # 禁用默认 static 路由
    app.extensions["prediction"] = PredictionSystem()  # 预测系统（四站模型）
    for module in (prediction, system):                # 注册蓝图
        app.register_blueprint(module.bp)

    @app.get("/")
    def index():
        """返回前端页面 frontend/index.html。"""
        return send_from_directory(ROOT / "frontend", "index.html")

    return app
