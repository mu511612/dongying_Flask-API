"""离线 COMSOL 仿真的启动前环境检查（不在线 API 使用）。

check_environment(model, mesh, region):
  - COMSOL_PYTHON（.venv-comsol 解释器）必须存在；
  - .mph 模型文件必须存在；
  - 只有 ONE 要求预先提供 .mphtxt 网格：DF/JH 在网格缺失时由适配器运行时从 COMSOL 导出，
    FS 从首次求解的数据导出坐标获取网格，均不强制。
"""
from pathlib import Path
from config.settings import COMSOL_PYTHON


def check_environment(model, mesh, region):
    """启动前环境检查：COMSOL_PYTHON 解释器与 .mph 模型必须存在；ONE 还要求 .mphtxt 网格存在，缺失抛 FileNotFoundError。"""
    if not Path(COMSOL_PYTHON).is_file():
        raise FileNotFoundError("COMSOL Python environment missing: " + COMSOL_PYTHON)
    if not model.is_file():
        raise FileNotFoundError(str(model))
    if region == "ONE" and not mesh.is_file():   # 仅 ONE 必须预先提供网格
        raise FileNotFoundError(str(mesh))
