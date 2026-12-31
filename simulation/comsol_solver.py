"""离线 COMSOL 适配脚本的子进程启动器（不在线 API 使用）。

launch(region, model, mesh, output, n, log):
  - 用 COMSOL_PYTHON 解释器运行 simulation/region_adapters/<region>.py；
  - 通过环境变量传递输入输出: TF_MODEL_FILE / TF_MESH_FILE / TF_OUTPUT_DIR / TF_N；
  - cwd 设为输出目录，stdout/stderr 重定向到 log 文件句柄；
  - 返回 subprocess.Popen，由 SimulationManager 用 poll()/terminate() 管理。
"""
import os, subprocess
from config.settings import ROOT, COMSOL_PYTHON
from .comsol_client import check_environment


def launch(region, model, mesh, output, n, log):
    """用 COMSOL_PYTHON 启动 simulation/region_adapters/<region>.py 子进程（cwd=输出目录，TF_* 环境变量传参），返回 subprocess.Popen。"""
    check_environment(model, mesh, region)
    env = dict(os.environ, TF_MODEL_FILE=str(model), TF_MESH_FILE=str(mesh), TF_OUTPUT_DIR=str(output), TF_N=str(n))
    return subprocess.Popen([COMSOL_PYTHON, str(ROOT / "simulation" / "region_adapters" / (region.lower() + ".py"))],
                            cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT)
