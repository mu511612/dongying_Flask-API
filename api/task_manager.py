"""预测任务管理系统（api/task_manager.py）。

核心类 PredictionSystem 负责:
  - 启动时加载 ONE/DF/FS/JH 四个地区的代理模型（surrogate.model_registry.load_region）；
  - 管理单次预测任务的生命周期（启动 / 后台步进 / 停止 / 切换地区）；
  - 把每一步的 4096 网格点场与生产井结果打包写入 raw_data（deque，最多 1000 条）；
  - 提供 SSE 流生成器 generate_event_stream（v1 格式，前端页面使用）与
    generate_event_stream_v2（v2 对象数组格式）。

线程模型:
  - 预测主体在后台 daemon 线程 _run_prediction 中运行，只持有 data_lock；
  - 控制类操作（start/stop/switch）持有 lifecycle 锁；锁的获取顺序固定为
    lifecycle -> data_lock（两把锁均为 RLock，允许同线程重入），避免死锁；
  - stop_prediction 会 join 工作线程，返回时旧任务已停止。

事件标识:
  - raw_data 中每条记录都有单调递增的 event_id，SSE 按 event_id 增量发送；
  - generation 在每次 start / switch 时自增，旧 SSE 连接发现 generation 变化后自行结束。
"""
import numpy as np
import json, time, threading, logging, traceback
from collections import deque
from datetime import datetime, timedelta
from config.regions import REGIONS_CONFIG
from surrogate.model_registry import load_region

MAX_DATA_POINTS = 1000
logger = logging.getLogger(__name__)


class NumpyEncoder(json.JSONEncoder):
    """SSE 输出用 JSON 编码器：把 numpy 标量/数组转成可序列化值（浮点保留 4 位）。"""

    def default(self, obj):
        """把 numpy 标量/数组转为 JSON 可序列化类型（整型→int，浮点→保留 4 位小数的 float，ndarray→list）。"""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return round(float(obj), 4)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


def format_number(value, decimal_places):
    """四舍五入到指定小数位；非数值/异常时返回 0.0。"""
    try:
        return round(float(value), decimal_places)
    except:
        return 0.0

def format_two_decimal(value):
    """四舍五入保留 2 位小数（见 format_number）。"""
    return format_number(value, 2)

def format_four_decimal(value):
    """四舍五入保留 4 位小数（见 format_number）。"""
    return format_number(value, 4)


class PredictionSystem:
    """四地区代理模型预测任务管理器（每个 Flask 应用一个实例）。"""

    def __init__(self):
        """初始化锁（data_lock 保护数据、lifecycle 串行控制流）、后台线程、generation、停止事件与 raw_data 队列等状态。"""
        self.data_lock = threading.RLock()       # 保护 raw_data 与各状态字段
        self.lifecycle = threading.RLock()       # 串行化 start/stop/switch 控制流
        self.worker = None                       # 当前后台预测线程
        self.generation = 0                      # 每次 start/switch 自增，用于让旧 SSE 流退出
        self.prediction_active = False
        self.stop_signal = threading.Event()     # 置位后 _run_prediction 循环退出
        self.raw_data = deque(maxlen=MAX_DATA_POINTS)   # 待 SSE 推送的事件队列（最多 1000 条）
        self.grid_basic_sent = False             # 本次预测是否已发送过 grid_basic
        self.grid_basic_data = None              # 当前地区的网格坐标+孔隙度+渗透率（4096 行）

        self.current_step_count = 0
        self.accumulated_hours = 0
        self.current_termination_count = None
        self.current_interval_hours = None
        self.prediction_start_time = None

        self.last_day = -1                       # 历史字段（当前实现每步都重新计算，未使用）
        self.cached_grid_predictions = None      # 最近一次全场预测（供 v2 流读取）
        self.cached_well_predictions = None      # 最近一次生产井预测
        self.production_well_indices = []        # 请求中的生产井名单

        self.regions = {}                        # 地区名 -> CnnLstmSurrogateModel
        self.current_region = None
        self.current_model = None

        for name, cfg in REGIONS_CONFIG.items():
            # 四个地区均为 CNN+LSTM 代理模型 (16^3 规则网格, 温度/压力/速度三场)
            try:
                model = load_region(name)
                self.regions[name] = model
                logger.info(f"✅ 加载地区 {name} (CNN+LSTM) 成功，网格点数: {len(model.grid_data)}")
            except Exception as e:
                logger.error(f"❌ 加载地区 {name} (CNN+LSTM) 失败:\n{traceback.format_exc()}")

        if not self.regions:
            raise RuntimeError("没有成功加载任何地区，请检查 model_assets 资产")
        # 默认地区为第一个成功加载的地区（REGIONS_CONFIG 顺序: ONE, DF, FS, JH）
        self.current_region = list(self.regions.keys())[0]
        self.current_model = self.regions[self.current_region]
        self._update_grid_basic()
        self.current_model.roll_predict_all_grids(24)   # 启动预热（推进到第一个 480h 模型步）
        logger.info(f"系统初始化完成，当前地区: {self.current_region}")

    def _update_grid_basic(self):
        """按当前地区模型缓存 4096 个网格点的坐标与孔隙度/渗透率（切换地区后刷新）。"""
        self.grid_basic_data = []
        for coord in self.current_model.grid_data:
            gid = coord['grid_id']
            poro, perm = self.current_model.grid_poro_perm.get(gid, (0.0, 0.0))
            self.grid_basic_data.append([
                gid,
                round(float(coord['x']), 2),
                round(float(coord['y']), 2),
                round(float(coord['z']), 2),
                format_two_decimal(poro),
                format_two_decimal(perm)
            ])

    def stop_prediction(self):
        """请求停止当前预测任务并等待后台线程退出（可重入）。"""
        with self.lifecycle:
            self.stop_signal.set()
            if self.worker and self.worker.is_alive():
                self.worker.join()               # 等后台线程处理完当前步再返回
            self.prediction_active = False

    def switch_region(self, region_name):
        """切换当前地区: 停止任务、清空事件队列、重建 grid_basic（模型 rollout 缓存不重置）。

        返回 (ok, message)。
        """
        with self.lifecycle:
            if region_name not in self.regions:
                return False, "地区不存在"
            self.stop_prediction()
            with self.data_lock:
                self.generation += 1             # 使旧的 SSE 流结束
                self.raw_data.clear()
                self.current_region = region_name
                self.current_model = self.regions[region_name]
                self._update_grid_basic()
            return True, "已切换"

    def start_prediction(self, wells_data, interval_hours, termination_count=None, region=None):
        """启动一次预测任务。

        参数:
            wells_data        : 校验后的井列表（well_index / type / rate [/ initial_temperature]）
            interval_hours    : 步长（小时，>0）
            termination_count : 终止步数；None 表示不限制（跑满 50 年自动结束）
            region            : 地区名；None 表示沿用当前地区
        返回:
            (True, "") 表示启动成功；否则 (False, 错误信息)
        """
        with self.lifecycle:
            if region and region not in self.regions:
                return False, "地区不存在"
            self.stop_prediction()               # 已有任务在跑时先停止
            if region:
                self.switch_region(region)
            with self.data_lock:
                self.generation += 1
                self.raw_data.clear()
                self.grid_basic_sent = False
                self.current_step_count = 0
                self.accumulated_hours = 0
                self.current_interval_hours = interval_hours
                self.current_termination_count = termination_count
                self.prediction_start_time = datetime.now()
                self.production_well_indices = [w['well_index'] for w in wells_data if w['type']=='production']
                # 根据井工况构造静态特征并重置温度/压力/速度三个模型的 rollout 缓存
                self.current_model.set_operating_conditions(wells_data)
                self.stop_signal.clear()
                self.prediction_active = True
            # 后台 daemon 线程逐步产生事件（进程退出时不会被阻塞）
            self.worker = threading.Thread(target=self._run_prediction,args=(wells_data,interval_hours,termination_count),daemon=True)
            self.worker.start()
            return True, ""

    def _run_prediction(self, wells_data, interval_hours, termination_count):
        """后台预测循环: step = 0,1,2,... 依次计算并写入 raw_data，直到停止/达到终止步数/超过 50 年。

        - termination_count=N 时会输出 step 0..N 共 N+1 条 ongoing 事件，然后追加 completed；
        - elapsed_hours = step × interval_hours；内部按 480h 模型步增量 rollout + 分数步插值；
        - 异常时追加 fail 事件；finally 中置 prediction_active=False。
        """
        try:
            step=0
            while not self.stop_signal.is_set():
                hours=step*interval_hours
                if hours > 912*480:              # 超过 50 年（913 个 20 天步）即结束
                    break
                grids=self.current_model.roll_predict_all_grids(hours)
                wells=[w for w in self.current_model.predict_wells(wells_data,hours) if w[0] in self.production_well_indices]
                with self.data_lock:
                    self.current_step_count=step
                    self.accumulated_hours=hours
                    self._save_result(grids,wells)
                if termination_count is not None and step>=termination_count:
                    break                        # 已输出 step = termination_count
                step+=1
            self._send_complete()
        except Exception as e:
            logger.exception("prediction failed")
            self._send_error(str(e))
        finally:
            self.prediction_active=False

    def _send_complete(self):
        """追加 'completed' 结束事件（与最后一步共用 step，event_id 继续递增）。"""
        data = {
            "step": self.current_step_count,
            "elapsed_hours": self.accumulated_hours,
            "task_status": "completed",
            "message": "预测完成"
        }
        with self.data_lock:
            data["event_id"] = self.raw_data[-1]["event_id"]+1 if self.raw_data else 0
            self.raw_data.append(data)

    def _send_error(self, msg):
        """追加 'fail' 事件（携带错误信息）。"""
        data = {
            "step": self.current_step_count,
            "elapsed_hours": self.accumulated_hours,
            "task_status": "fail",
            "error_message": msg
        }
        with self.data_lock:
            data["event_id"] = self.raw_data[-1]["event_id"]+1 if self.raw_data else 0
            self.raw_data.append(data)

    def _save_result(self, grid_pred, well_pred):
        """把一步的 4096 网格点与生产井结果格式化为 v1 ongoing 事件并追加到 raw_data。

        - 单位: 温度 K（temperature_C + 273.15）、压力 Pa、速度为单位方向向量（模=1，无量纲）；
        - 温度/压力保留 2 位小数，速度分量保留 4 位小数；
        - grid_basic（网格坐标 + 孔隙度 + 渗透率）只在本次预测的首条事件中携带一次；
        - 调用方需已持有 data_lock（RLock 可重入）。
        """
        if self.prediction_start_time:
            dt = self.prediction_start_time + timedelta(hours=self.accumulated_hours)
            timestamp_str = dt.isoformat()
        else:
            timestamp_str = datetime.now().isoformat()

        grids_data = []
        for g in grid_pred:
            gid = g["grid_id"]
            temp_k = g["temperature_C"] + 273.15     # 模型输出为 ℃，接口统一返回 K
            press_pa = g["pressure_Pa"]
            vx, vy, vz = g["velocity_ms"]
            grids_data.append([
                gid,
                format_two_decimal(temp_k),
                format_two_decimal(press_pa),
                format_four_decimal(vx),
                format_four_decimal(vy),
                format_four_decimal(vz)
            ])

        well_data = []
        for w in well_pred:
            well_data.append([
                w[0],
                format_two_decimal(w[1]),
                format_two_decimal(w[2])
            ])

        output = {
            "step": self.current_step_count,
            "elapsed_hours": self.accumulated_hours,
            "timestamp": timestamp_str,
            "task_status": "ongoing",
            "predicted_field": {
                "unit": {
                    "temperature": "K",
                    "pressure": "Pa",
                    "vector": "1"
                },
                "grids": {
                    "header": ["grid_id", "temperature", "pressure", "vector_x", "vector_y", "vector_z"],
                    "data": grids_data
                }
            },
            "production_wells": {
                "header": ["well_index", "temperature", "pressure"],
                "data": well_data
            }
        }

        if not self.grid_basic_sent and self.grid_basic_data:
            output["grid_basic"] = {
                "header": ["grid_id", "x_coord", "y_coord", "z_coord", "porosity", "permeability"],
                "data": self.grid_basic_data
            }
            self.grid_basic_sent = True

        with self.data_lock:
            output["event_id"] = self.raw_data[-1]["event_id"]+1 if self.raw_data else 0
            self.raw_data.append(output)

    def generate_event_stream(self, v2=False):
        """SSE 事件流生成器（每 50ms 轮询一次 raw_data）。

        v1 (v2=False): 逐条发送 raw_data 中新增的 v1 格式事件（前端页面 /api/stream_raw_data 使用）。
        v2 (v2=True) : 把 ongoing 事件转换为对象数组格式 grid_fields
                       （temperature_K / pressure_Pa 取已格式化的 2 位小数，velocity_ms 4 位小数），
                       并附加 region 字段；/api/stream_raw_data_v2 使用。
        结束条件: 发送到 completed / fail 事件；或期间 generation 变化（有新任务/切换地区）；
                  或任务未在运行且没有可发送事件。
        """
        generation=self.generation
        last=-1
        while True:
            with self.data_lock:
                if generation != self.generation: return
                items=[i for i in self.raw_data if i['event_id']>last]
                active=self.prediction_active
            for item in items:
                last=item['event_id']
                if v2 and item.get('task_status')=='ongoing':
                    rows=item['predicted_field']['grids']['data']
                    item=dict(item,region=self.current_region,grid_fields={'unit':{'temperature':'K','pressure':'Pa','velocity':'1'},'data':[{'grid_id':r[0],'temperature_K':r[1],'pressure_Pa':r[2],'velocity_ms':r[3:]} for r in rows]})
                yield f"data: {json.dumps(item,cls=NumpyEncoder)}\n\n"
                if item.get('task_status') in ('completed','fail'): return
            if not active and not items: return
            time.sleep(.05)

    def generate_event_stream_v2(self):
        """v2 格式 SSE 流（委托 generate_event_stream(v2=True)）。"""
        return self.generate_event_stream(True)

    def get_status(self):
        """返回当前系统状态字典（/api/health、/api/metrics 使用）。"""
        with self.data_lock:
            return {
                "prediction_active": self.prediction_active,
                "data_points_count": len(self.raw_data),
                "grid_points_count": len(self.grid_basic_data) if self.grid_basic_data else 0,
                "current_step_count": self.current_step_count,
                "current_termination_count": self.current_termination_count,
                "current_interval_hours": self.current_interval_hours,
                "current_region": self.current_region,
                "available_regions": list(self.regions.keys())
            }
