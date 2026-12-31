"""离线 COMSOL 批量仿真任务管理（不在线 API 使用）。

SimulationManager 管理若干"启动一个适配器子进程"的离线任务:
  - start(region, n): 校验参数（region 合法、n 为 1~100 的整数、全局同时只允许 1 个任务在跑），
    环境预检（check_environment）通过后创建 storage/hdf5/<task_id>/ 并启动子进程；
  - status(task_id): 返回 {task_id, status(running/completed/failed), samples, requested, returncode}；
    completed 判定 = 子进程 returncode==0 且 samples/sim_*.h5 数量 == requested；
  - stop(task_id): 调用 proc.terminate() 仅终止 Python 适配器子进程
    （不保证其拉起的 COMSOL server 退出）。

注意:
  - 任务表只保存在内存（self.jobs），进程重启后丢失；
  - 原在线接口 POST /api/simulation、GET /api/tasks/<id>、POST /api/tasks/<id>/stop 已移除，
    本管理器仅作为离线批处理的辅助代码保留。
"""
import uuid, threading, shutil
from .comsol_client import check_environment
from config.settings import STORAGE
from config.regions import REGION_CFG
from .comsol_solver import launch


class SimulationManager:
    """COMSOL 适配器子进程任务管理器（单并发、内存记录）。"""

    def __init__(self):
        """初始化空任务表 self.jobs 与互斥锁 self.lock。"""
        self.jobs = {}                          # task_id -> (Popen, 输出目录 Path, 请求样本数 n)
        self.lock = threading.Lock()

    def start(self, region, n):
        """启动一个离线仿真任务并返回 task_id。

        输入约定: storage/input/<region>/<region> 1.1.mph；
        网格: ONE/DF 为 <region> 1.1.mphtxt，FS/JH 为 <region>_1.1_mesh.mphtxt；
        输出目录: storage/hdf5/<task_id>/（适配器写 samples/sim_XXXX.h5 与 console.log）。
        """
        if region not in REGION_CFG or type(n) is not int or not 1 <= n <= 100:
            raise ValueError("invalid region or sample count")
        with self.lock:
            if any(j[0].poll() is None for j in self.jobs.values()):
                raise ValueError("COMSOL busy")            # 全局单并发
            jid = uuid.uuid4().hex
            out = STORAGE / "hdf5" / jid
            model = STORAGE / "input" / region / (region + " 1.1.mph")
            mesh = STORAGE / "input" / region / (region + " 1.1.mphtxt" if region in ("ONE", "DF") else region + "_1.1_mesh.mphtxt")
            check_environment(model, mesh, region)         # 预检失败时不创建输出目录
            out.mkdir(parents=True)
            try:
                with (out / "console.log").open("w") as log:
                    proc = launch(region, model, mesh, out, n, log)
            except Exception:
                shutil.rmtree(out)                         # 启动失败清理已建目录
                raise
            self.jobs[jid] = (proc, out, n)
            return jid

    def status(self, jid):
        """查询任务状态；未知 task_id 抛 KeyError。"""
        proc, out, n = self.jobs[jid]
        code = proc.poll()
        count = len(list((out / "samples").glob("sim_*.h5")))
        return dict(task_id=jid,
                    status="running" if code is None else "completed" if code == 0 and count == n else "failed",
                    samples=count, requested=n, returncode=code)

    def stop(self, jid):
        """终止适配器 Python 子进程并返回最新状态（外部 COMSOL server 可能残留）。"""
        proc, _, _ = self.jobs[jid]
        if proc.poll() is None:
            proc.terminate()
        return self.status(jid)


manager = SimulationManager()
