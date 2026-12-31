"""全局配置：项目根目录、监听地址/端口与外部工具路径（可由环境变量覆盖）。

环境变量:
    THERMAL_HOST  监听地址，默认 127.0.0.1（仅本机访问；Docker 镜像中设为 0.0.0.0）
    THERMAL_PORT  监听端口，默认 4605
    COMSOL_PYTHON 离线 COMSOL 适配脚本使用的 Python 解释器，
                  默认 <项目根>/.venv-comsol/Scripts/python.exe（由 install.bat 创建）
"""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]   # ThermalFlowPlatform/ 项目根目录
HOST = os.getenv("THERMAL_HOST", "127.0.0.1")
PORT = int(os.getenv("THERMAL_PORT", "4605"))
STORAGE = ROOT / "storage"                   # 运行期/离线数据目录（storage/input 等）
COMSOL_PYTHON = os.getenv("COMSOL_PYTHON", str(ROOT / ".venv-comsol" / "Scripts" / "python.exe"))
