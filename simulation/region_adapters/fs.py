# geothermal_model_FS.py
# 重构版适配：模型/网格/输出目录与样本数由环境变量 TF_MODEL_FILE / TF_MESH_FILE / TF_OUTPUT_DIR / TF_N 传入
# 由 geothermal_model_JH.py 适配 FS（丰收站采灌场）：
#   1. 模型文件换成 FS 1.1.mph
#   2. 井数量：7 口生产井 + 7 口注入井（共 14 口）
#   3. 井速率参数为 pump1~pump14，单位 [l/s]（体积流量，1 l/s 水 ≈ 1 kg/s），
#      由周期性分段函数 <井名>_rate(t) 控制（周期 365 d，开 133 d / 关 232 d），
#      幅值参数 pumpN 带显式单位 [l/s]（与 JH 的无量纲 pump_<井名>、ONE/DF 的 [kg/s] 均不同）
#   4. 流动驱动参数用 deltaH（与 DF/JH 一致，ONE 脚本遗留的 dp_dz 在 FS 1.1 中不存在）
#   5. FS 1.1 无独立 .mphtxt 网格文件，脚本运行时自动从 COMSOL 导出网格
#   6. FS 1.1 研究已内置 20 天/步、0~50 年（913 步），无需改时间步
#
# 注入温度 T_inj ∈ [288.15, 298.15] K（293.15±5）；井速率 15-35 l/s，步长 2

"""FS 站（15 维静态特征：7 生产 + 7 注入）COMSOL 离线批量仿真适配器（MPh）。"""
import os
import re
import sys
import time
import gc

# Windows 下 stdout/stderr 重定向到文件时默认用 GBK，改为 UTF-8 便于日志监控
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
import json
import h5py
import numpy as np
from pathlib import Path
from scipy.stats.qmc import LatinHypercube
from scipy.spatial import cKDTree

try:
    import mph
except ImportError:
    print("请先安装 mph 库: pip install mph")
    sys.exit(1)

# ============================================================
# 全局配置
# ============================================================
BASE_DIR = Path(__file__).parent.resolve()
# 路径由环境变量传入（离线运行示例见 README）:
#   TF_MODEL_FILE : FS 1.1.mph 模型文件（约 1.11 GB）
#   TF_OUTPUT_DIR : 输出目录（样本写到 <OUTPUT_DIR>/samples/sim_XXXX.h5，100 个约需 7-9 GB）
#   TF_MESH_FILE  : 网格文件；若不存在，脚本会自动从 COMSOL 导出生成
# =====================================================================
MODEL_FILE = os.environ["TF_MODEL_FILE"]
OUTPUT_DIR = os.environ["TF_OUTPUT_DIR"]
MESH_FILE = os.environ["TF_MESH_FILE"]
DATA_EXPORT_FILE = str(Path(OUTPUT_DIR) / "data_export.txt")
DATA_EXPORT_TAG = "dataFS"       # 全新导出节点，避免与 FS 模型内置 data1/data2 冲突
MESH_EXPORT_TAG = "meshFS"       # 全新网格导出节点
COMSOL_PORT = None               # 使用默认端口 (自动启动 COMSOL)
N_SIMULATIONS = int(os.environ.get("TF_N", "1"))
RANDOM_SEED = 42

FIELD_NAMES = ["p", "T", "dl.u", "dl.v", "dl.w"]
N_FIELDS = len(FIELD_NAMES)

# 井定义 —— FS：7 生产 + 7 注入（pumpN 为体积流量 [l/s]）
# 生产井 pump8~pump14（对应 SC3/XDC2/XDC1/XDC4/XSC7/XDC6/XDC5）
# 注入井 pump1~pump7（对应 XDG1/XDG2/XDG4/XDG5/XDG6/XSG3/XSG7）
PRODUCTION_WELLS = [
    "pump8", "pump9", "pump10", "pump11", "pump12", "pump13", "pump14",
]
INJECTION_WELLS = [
    "pump1", "pump2", "pump3", "pump4", "pump5", "pump6", "pump7",
]
ALL_WELLS = PRODUCTION_WELLS + INJECTION_WELLS
N_PROD = len(PRODUCTION_WELLS)
N_INJ = len(INJECTION_WELLS)

# 速率范围：15-35 l/s，步长 2（1 l/s 水 ≈ 1 kg/s，数值与 ONE/DF/JH 的 kg/s 一致）
RATE_OPTIONS = np.arange(15, 36, 2, dtype=float)   # 15,17,19,...,35

# FS 物理常量：地温梯度、水头梯度、地表温度、井半径（与 JH/DF 一致）
STATIC_PARAMS = {
    "delta_Tz": 0.035,       # 地温梯度 [K/m]
    "deltaH": 1,             # 水头梯度 [mm/m]（FS 用，替代 ONE 的 dp_dz）
    "T_top": 285.95,         # 地表温度 [K]
    "r_bore": 1,             # 井半径 [m]
}

T_INJ_BASE = 293.15
T_INJ_LO = -5.0
T_INJ_HI = 5.0

VARIABLE_NAMES = ["T_inj"] + PRODUCTION_WELLS + INJECTION_WELLS

os.makedirs(OUTPUT_DIR, exist_ok=True)
Path(OUTPUT_DIR, "samples").mkdir(exist_ok=True)
Path(OUTPUT_DIR, "logs").mkdir(exist_ok=True)

# ============================================================
# 采样函数
# ============================================================
def build_lhs_samples(n_sim: int, seed: int = 42):
    """生成 n_sim 组注采工况：T_inj 一维 LHS∈[288.15,298.15]K；生产井速率从 RATE_OPTIONS 随机；注入井按注采平衡分配；返回 dict{参数名: 数组}。"""
    rng = np.random.default_rng(seed)

    # ---------- 1. 注入温度 T_inj：一维 LHS ----------
    sampler = LatinHypercube(d=1, seed=seed)
    unit = sampler.random(n=n_sim).flatten()
    T_inj_samples = T_INJ_BASE + T_INJ_LO + unit * (T_INJ_HI - T_INJ_LO)

    # ---------- 2. 生产井速率：从离散集合随机抽样 ----------
    prod_rates = np.zeros((n_sim, N_PROD), dtype=float)
    for i in range(N_PROD):
        prod_rates[:, i] = rng.choice(RATE_OPTIONS, size=n_sim, replace=True)

    # ---------- 3. 注入井速率：按注采平衡分配 ----------
    inj_rates = np.zeros((n_sim, N_INJ), dtype=float)
    for sim in range(n_sim):
        total_prod = prod_rates[sim, :].sum()

        inj = np.full(N_INJ, 15.0)
        remain = total_prod - N_INJ * 15.0

        n2 = int(remain // 2)
        for _ in range(n2):
            available = [i for i in range(N_INJ) if inj[i] < 35.0]
            if not available:
                break
            inj[rng.choice(available)] += 2.0

        remain -= 2.0 * n2
        if remain >= 1.0:
            available = [i for i in range(N_INJ) if inj[i] < 35.0]
            if available:
                inj[rng.choice(available)] += remain

        inj_rates[sim, :] = inj

    # ---------- 4. 组装 samples 字典 ----------
    samples = {}
    samples["T_inj"] = T_inj_samples
    for idx, w in enumerate(PRODUCTION_WELLS):
        samples[w] = prod_rates[:, idx]
    for idx, w in enumerate(INJECTION_WELLS):
        samples[w] = inj_rates[:, idx]

    # ---------- 5. 自检（防呆） ----------
    for w in INJECTION_WELLS:
        assert samples[w].max() > 0, \
            f"注入井 {w} 采样值全为 0，检查 build_lhs_samples"

    for i in range(n_sim):
        prod_sum = sum(samples[w][i] for w in PRODUCTION_WELLS)
        inj_sum = sum(samples[w][i] for w in INJECTION_WELLS)
        assert abs(prod_sum - inj_sum) < 1e-6, \
            f"sim {i} 注采不平衡: 生产={prod_sum}, 注入={inj_sum}"

    return samples

def build_static_features(params: dict) -> np.ndarray:
    """按 VARIABLE_NAMES 顺序组装静态特征向量 [T_inj, 生产井速率…, 注入井速率…]（float32），顺序与训练静态特征一致。"""
    feature_list = [params["T_inj"]]
    for w in PRODUCTION_WELLS:
        feature_list.append(params[w])
    for w in INJECTION_WELLS:
        feature_list.append(params[w])
    return np.array(feature_list, dtype=np.float32)

PARAM_UNITS = {
    "delta_Tz": "K/m",
    "deltaH": "mm/m",
    "T_top": "K",
    "r_bore": "m",
}

def set_global_parameters(model, params: dict):
    """把工况写入 COMSOL 全局参数（T_inj[K]、各井速率 [kg/s] 或 [l/s]/无量纲）及 STATIC_PARAMS。"""
    for name, value in STATIC_PARAMS.items():
        unit = PARAM_UNITS.get(name, "")
        model.parameter(name, f"{value}[{unit}]" if unit else f"{value}")
    model.parameter("T_inj", f"{params['T_inj']}[K]")
    for wname in ALL_WELLS:
        if wname in params:
            # FS 的 pumpN 为体积流量参数，带显式单位 [l/s]
            # （1 l/s 水 ≈ 1 kg/s，数值上与 ONE/DF 的 [kg/s] 一致）
            model.parameter(wname, f"{params[wname]}[l/s]")

# ============================================================
# 导出节点配置
# ============================================================
def ensure_data_export(model, export_tag, data_file, field_exprs):
    """确保 COMSOL 结果导出节点存在并配置：表达式 FIELD_NAMES (p,T,dl.u,dl.v,dl.w)、spreadsheet 格式、全部时间层。"""
    java = model.java
    existing_tags = [str(t) for t in java.result().export().tags()]
    if export_tag not in existing_tags:
        print(f"创建导出节点 {export_tag}")
        java.result().export().create(export_tag, "Data")

    node = java.result().export(export_tag)
    # 修复: 绑定 Solution(解) 数据集, 而非第一个数据集。
    # 网格数据集(如 FS 的 Grid 3D 1)上没有因变量(压力 p), 导出会报 "变量 p 未定义"。
    sol_tag = None
    for _t in java.result().dataset().tags():
        try:
            if str(java.result().dataset(_t).getType()) == "Solution":
                sol_tag = str(_t)
                break
        except Exception:
            pass
    if sol_tag is None:  # 兜底: 找不到 Solution 数据集时退回第一个数据集
        _all = [str(t) for t in java.result().dataset().tags()]
        sol_tag = _all[0] if _all else None
    if sol_tag:
        node.set("data", sol_tag)

    node.set("exporttype", "text")
    node.set("struct", "spreadsheet")
    node.set("header", "on")
    node.set("includecoords", "on")
    node.set("fullprec", "off")
    node.set("separator", ",")
    node.set("filename", data_file)

    # 单节点联合导出全部场量(与 ONE/DF 一致): 用 setIndex 逐项设置 expr 数组
    for i, expr in enumerate(field_exprs):
        node.setIndex("expr", expr, i)

    try:
        node.set("looplevelinput", "all")
    except:
        try:
            node.setIndex("looplevelinput", "all", 0)
        except:
            print("警告: 无法设置 looplevelinput，导出可能不包含全部时间步")

def ensure_mesh_export(model, export_tag, mesh_file):
    """导出网格为 mphtxt（FS 1.1 无独立网格文件，从 mph 导出）。"""
    java = model.java
    existing_tags = [str(t) for t in java.result().export().tags()]
    if export_tag not in existing_tags:
        print(f"创建网格导出节点 {export_tag}")
        java.result().export().create(export_tag, "Mesh")

    node = java.result().export(export_tag)
    node.set("type3D", "mphascii")
    node.set("filename", mesh_file)
    node.set("alwaysask", "off")
    node.run()
    print(f"网格已导出: {mesh_file}")

def run_data_export(model, export_tag: str):
    """运行数据导出节点，写出 data_export 文本文件。"""
    model.java.result().export(export_tag).run()


def clear_solution(model):
    """清除 COMSOL 解，释放内存。100 次顺序求解若不逐次清解，COMSOL 侧会累积解导致 OOM。"""
    try:
        model.clear()
    except Exception as e:
        print(f"清除 COMSOL 解失败(可忽略): {e}")

# ============================================================
# 数据解析（支持逗号分隔，并提取头部时间值）
# ============================================================
def parse_data_export(data_file, expected_fields=N_FIELDS, return_times=True):
    """解析 COMSOL 导出文本：从头部注释提取时间值(年)，数值块按 (time, fields, nodes) 重塑，返回 (vertices, field_sequences, time_values)。"""
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"导出文件不存在: {data_file}")
    if os.path.getsize(data_file) == 0:
        raise RuntimeError(f"导出文件为空: {data_file}")

    with open(data_file, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.rstrip("\n") for line in f]

    time_values = None
    if return_times:
        time_pattern = re.compile(r'@ t=([0-9.]+)')
        found_line = None
        for line in lines:
            if line.startswith('%') and 'X,Y,Z' in line and '@ t=' in line:
                found_line = line
                break
        if found_line:
            times = time_pattern.findall(found_line)
            if times:
                seen = set()
                unique_times = []
                for t in times:
                    if t not in seen:
                        seen.add(t)
                        unique_times.append(t)
                time_values = np.array([float(t) for t in unique_times], dtype=np.float64)
                print(f"从文件头部解析到 {len(time_values)} 个唯一时间值: {time_values[:5]}... (单位: 年)")
            else:
                print("警告: 在注释行中未找到时间值，将使用索引作为时间")
        else:
            print("警告: 未找到包含时间点的注释行，将使用索引作为时间")

    numeric_start = None
    for i, line in enumerate(lines):
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("%"):
            continue
        parts = s.split(',')
        if len(parts) < 4:
            parts = s.split()
        if len(parts) >= 4:
            try:
                float(parts[0])
                float(parts[1])
                float(parts[2])
                numeric_start = i
                break
            except ValueError:
                continue

    if numeric_start is None:
        print("最后5行内容:")
        for line in lines[-5:]:
            print(line)
        raise RuntimeError("无法在数据文件中找到数值块。")

    # 读取数值数据（CSV格式）——float32 直接读，避免 float64 造成的内存峰值（上次 OOM 主因之一）
    import io
    data_str = "\n".join(lines[numeric_start:])
    try:
        data = np.loadtxt(io.StringIO(data_str), delimiter=',', dtype=np.float32)
    except Exception:
        data = np.genfromtxt(io.StringIO(data_str), delimiter=None, dtype=np.float32)
    del data_str  # 立即释放拼接字符串

    if data.ndim == 1:
        data = data[np.newaxis, :]

    n_nodes, n_cols = data.shape
    vertices = data[:, :3].astype(np.float64)

    expr_cols = n_cols - 3
    if expr_cols % expected_fields != 0:
        raise RuntimeError(f"表达式列数 {expr_cols} 不能整除场量数 {expected_fields}")
    n_time_steps = expr_cols // expected_fields
    print(f"检测到时间步数: {n_time_steps}")

    if time_values is not None:
        if len(time_values) != n_time_steps:
            print(f"警告: 解析到的时间值数量 ({len(time_values)}) 与数据块时间步数 ({n_time_steps}) 不一致，将使用索引作为时间")
            time_values = np.arange(n_time_steps, dtype=np.float64)
    else:
        time_values = np.arange(n_time_steps, dtype=np.float64)

    expr_data = data[:, 3:]
    expr_data = expr_data.reshape(n_nodes, n_time_steps, expected_fields)
    field_sequences = np.transpose(expr_data, (1, 2, 0)).astype(np.float32)

    return vertices, field_sequences, time_values

# ============================================================
# 网格解析
# ============================================================
def parse_int_from_comment_line(line):
    """解析 mphtxt 中形如 'N # 注释' 的整数计数。"""
    m = re.match(r"\s*([0-9]+)\s*#", line)
    if not m:
        raise RuntimeError(f"无法解析整数: {line}")
    return int(m.group(1))

def next_data_line(lines, i):
    """跳过空行/注释行，返回下一个数据行下标。"""
    n = len(lines)
    while i < n and (not lines[i].strip() or lines[i].strip().startswith("#")):
        i += 1
    return i

def parse_mphtxt_mesh(mesh_file):
    """解析 COMSOL mphtxt 网格：返回顶点坐标 (N_v,3) m、四面体单元连接 tet_conn (N_t,4) 与几何索引。"""
    with open(mesh_file, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.rstrip("\n") for line in f]
    n = len(lines)
    n_vertices = None
    i = 0
    for idx, line in enumerate(lines):
        if "# number of mesh vertices" in line:
            n_vertices = parse_int_from_comment_line(line)
            i = idx + 1
            break
    if n_vertices is None:
        raise RuntimeError("未找到网格顶点数量。")
    while i < n and "# Mesh vertex coordinates" not in lines[i]:
        i += 1
    if i >= n:
        raise RuntimeError("未找到顶点坐标块。")
    i += 1
    coords = []
    while i < n and len(coords) < n_vertices:
        if not lines[i].strip() or lines[i].strip().startswith("#"):
            i += 1
            continue
        vals = [float(x) for x in lines[i].split()]
        if len(vals) != 3:
            raise RuntimeError(f"坐标格式错误 {i+1}")
        coords.append(vals)
        i += 1
    vertices = np.array(coords, dtype=np.float64)
    while i < n and "# number of element types" not in lines[i]:
        i += 1
    if i >= n:
        raise RuntimeError("未找到单元类型数量。")
    n_types = parse_int_from_comment_line(lines[i])
    i += 1
    element_types = []
    for type_idx in range(n_types):
        while i < n and f"# Type #{type_idx}" not in lines[i]:
            i += 1
        if i >= n:
            raise RuntimeError(f"未找到 Type #{type_idx}")
        i += 1
        while i < n and (not lines[i].strip() or lines[i].strip().startswith("#")):
            i += 1
        m = re.match(r"\s*\d+\s+([A-Za-z0-9_]+)\s+# type name", lines[i].strip())
        if not m:
            raise RuntimeError(f"无法解析类型名称: {lines[i]}")
        type_name = m.group(1)
        i += 1
        while i < n and (not lines[i].strip() or lines[i].strip().startswith("#")):
            i += 1
        n_verts_per_elem = parse_int_from_comment_line(lines[i])
        i += 1
        while i < n and (not lines[i].strip() or lines[i].strip().startswith("#")):
            i += 1
        n_elems = parse_int_from_comment_line(lines[i])
        i += 1
        while i < n and "# Elements" not in lines[i]:
            i += 1
        i += 1
        elems = []
        while i < n and len(elems) < n_elems:
            if not lines[i].strip() or lines[i].strip().startswith("#"):
                i += 1
                continue
            elems.append([int(x) for x in lines[i].split()])
            i += 1
        elems = np.array(elems, dtype=np.int64)
        while i < n and "# number of geometric entity indices" not in lines[i]:
            i += 1
        n_geom = parse_int_from_comment_line(lines[i])
        i += 1
        while i < n and "# Geometric entity indices" not in lines[i]:
            i += 1
        i += 1
        geom_idx = []
        while i < n and len(geom_idx) < n_geom:
            if not lines[i].strip() or lines[i].strip().startswith("#"):
                i += 1
                continue
            geom_idx.append(int(lines[i].strip()))
            i += 1
        geom_idx = np.array(geom_idx, dtype=np.int64)
        element_types.append({
            "type_name": type_name,
            "n_verts_per_elem": n_verts_per_elem,
            "elements": elems,
            "geom_idx": geom_idx,
        })
    tet_conn = None
    tet_geom_idx = None
    for et in element_types:
        if et["type_name"].lower().startswith("tet") and et["n_verts_per_elem"] == 4:
            tet_conn = et["elements"]
            tet_geom_idx = et["geom_idx"]
            break
    if tet_conn is None:
        raise RuntimeError("未找到四面体单元块。")
    return vertices, tet_conn, tet_geom_idx

# ============================================================
# 保存样本
# ============================================================
def save_sample_h5(sim_idx, params, mesh_vertices, tet_conn, tet_geom_idx,
                   field_sequences_on_mesh, time_values, nn_idx, nn_distance):
    """保存单个样本 sim_XXXX.h5（mesh_vertices/tet_conn/field_sequences(913,5,N_v)/static_features/time_values 等）。"""
    out_h5 = Path(OUTPUT_DIR) / "samples" / f"sim_{sim_idx:04d}.h5"
    static_features = build_static_features(params)
    with h5py.File(out_h5, "w") as hf:
        hf.create_dataset("mesh_vertices", data=mesh_vertices, compression="gzip")
        hf.create_dataset("tet_conn", data=tet_conn, compression="gzip")
        hf.create_dataset("tet_geom_idx", data=tet_geom_idx, compression="gzip")
        hf.create_dataset("field_sequences", data=field_sequences_on_mesh, compression="gzip")
        hf.create_dataset("field_names", data=np.array(FIELD_NAMES, dtype="S"))
        hf.create_dataset("static_features", data=static_features)
        hf.create_dataset("time_values", data=time_values.astype(np.float64))
        hf.create_dataset("nn_idx", data=nn_idx)
        hf.create_dataset("nn_distance", data=nn_distance)
        all_params = {**STATIC_PARAMS, **params}
        hf.attrs["params_json"] = json.dumps({k: float(v) for k, v in all_params.items()})
    return str(out_h5)

def completed_indices():
    """扫描输出目录中已有的 sim_XXXX.h5，返回已完成样本索引集合（用于断点续跑）。"""
    done = set()
    sample_dir = Path(OUTPUT_DIR) / "samples"
    for p in sample_dir.glob("sim_*.h5"):
        try:
            idx = int(p.stem.split("_")[1])
            with h5py.File(p, "r") as hf:
                if "field_sequences" in hf:
                    done.add(idx)
        except Exception:
            pass
    return done

def find_study_tag(model) -> str:
    """返回 COMSOL 模型中第一个 study 标签（默认 std1）。"""
    try:
        tags = list(model.java.study().tags())
        if tags:
            return str(tags[0])
    except:
        pass
    return "std1"

# ============================================================
# 主程序
# ============================================================
def main():
    """脚本主流程：解析网格→按 LHS 生成工况→连接 COMSOL→逐样本设置参数、求解、导出、解析并对齐网格保存 h5。"""
    print("运行 FS 版脚本（7 生产井 + 7 注入井，速率范围 15-35 l/s）")
    print("COMSOL 模型:", MODEL_FILE)
    print("导出文件:", DATA_EXPORT_FILE)
    print("仿真次数:", N_SIMULATIONS)

    samples = build_lhs_samples(N_SIMULATIONS, RANDOM_SEED)
    param_csv = Path(OUTPUT_DIR) / "parameter_table.csv"
    with open(param_csv, "w") as f:
        f.write("sim_idx," + ",".join(VARIABLE_NAMES) + "\n")
        for i in range(N_SIMULATIONS):
            row = [str(float(samples[name][i])) for name in VARIABLE_NAMES]
            f.write(f"{i}," + ",".join(row) + "\n")
    print("参数表保存至:", param_csv)

    # 连接 COMSOL
    if COMSOL_PORT is None:
        client = mph.start()
    else:
        try:
            client = mph.start(port=COMSOL_PORT)
        except:
            client = mph.Client(port=COMSOL_PORT)

    model = client.load(MODEL_FILE)
    study_tag = find_study_tag(model)
    print("研究标签:", study_tag)

    # 确保导出节点（单节点联合导出全部场量，与 ONE/DF 一致）
    ensure_data_export(model, DATA_EXPORT_TAG, DATA_EXPORT_FILE, FIELD_NAMES)

    done = completed_indices()
    if done:
        print(f"已完成 {len(done)} 个仿真，跳过: {sorted(done)}")

    log_path = Path(OUTPUT_DIR) / "logs" / "run_log.txt"
    summary_rows = []
    mesh_vertices = None   # 首次求解后从数据导出节点坐标获得（求解网格，非几何网格）

    for sim_idx in range(N_SIMULATIONS):
        if sim_idx in done:
            continue
        print(f"\n{'='*60}\n仿真 {sim_idx+1}/{N_SIMULATIONS} (索引 {sim_idx})\n{'='*60}")

        params = {name: float(samples[name][sim_idx]) for name in VARIABLE_NAMES}
        set_global_parameters(model, params)

        if os.path.exists(DATA_EXPORT_FILE):
            os.remove(DATA_EXPORT_FILE)

        t0 = time.time()
        print("开始求解...")
        try:
            model.java.study(study_tag).run()
        except Exception as e:
            print(f"求解失败: {e}")
            continue
        solve_time = time.time() - t0
        print(f"求解完成，耗时 {solve_time:.1f} 秒")

        print(f"运行导出 {DATA_EXPORT_TAG}...")
        try:
            run_data_export(model, DATA_EXPORT_TAG)
        except Exception as e:
            print(f"导出失败: {e}")
            continue

        if not os.path.exists(DATA_EXPORT_FILE) or os.path.getsize(DATA_EXPORT_FILE) == 0:
            print(f"错误：导出文件为空或未生成")
            continue
        print(f"导出文件大小: {os.path.getsize(DATA_EXPORT_FILE)} 字节")

        # 解析导出文件（单文件，5 场量联合，与 ONE/DF 一致）
        try:
            vertices_data, field_sequences, time_values = parse_data_export(
                DATA_EXPORT_FILE, N_FIELDS, return_times=True)
        except Exception as e:
            print(f"解析导出文件失败: {e}")
            try:
                with open(DATA_EXPORT_FILE, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                    print("文件前 2000 字符:\n", content[:2000])
            except Exception:
                pass
            continue

        n_ts = field_sequences.shape[0]
        print(f"导出数据: 时间步 {n_ts}, 场量 {field_sequences.shape[1]}, 节点 {field_sequences.shape[2]}")
        print(f"时间值范围: {time_values[0]} ~ {time_values[-1]} 年")

        # 直接用求解网格节点作为 mesh_vertices（场量就在这些点上，无对齐误差）。
        # 转换脚本 h5_to_routeA 用 Delaunay(mesh_vertices) 重新剖分，不需要 tet_conn。
        if mesh_vertices is None:
            mesh_vertices = vertices_data.astype(np.float64)
            print(f"求解网格节点数: {mesh_vertices.shape[0]}（直接用数据导出节点，对齐距离=0）")
        else:
            d = float(np.abs(vertices_data - mesh_vertices).max())
            if d > 1e-6:
                print(f"[警告] 本次导出节点与首仿真 mesh_vertices 最大差 {d:.3g} m，网格可能不一致")

        # 速度诊断：泵开时刻 (t=0) 与泵关时刻 (t=200 d≈0.548 年) 的 |v|
        try:
            vmag = np.sqrt((field_sequences[:, 2:, :].astype(np.float64) ** 2).sum(axis=1))
            i_off = int(np.argmin(np.abs(time_values - (200.0 / 365.0))))
            print(f"[诊断] |v| 泵开(t=0) max={vmag[0].max():.3e} mean={vmag[0].mean():.3e} m/s | "
                  f"泵关(t≈{time_values[i_off]:.3f}年) max={vmag[i_off].max():.3e} m/s")
        except Exception as e:
            print(f"[诊断] 速度统计失败: {e}")

        # 场量已在 mesh_vertices 上，无需 KDTree 对齐
        field_on_mesh = field_sequences
        tet_conn = np.zeros((0, 4), dtype=np.int64)                       # 转换脚本不用，占位
        tet_geom_idx = np.zeros((0,), dtype=np.int64)
        nn_idx_ref = np.arange(mesh_vertices.shape[0], dtype=np.int64)    # identity
        dist_ref = np.zeros(mesh_vertices.shape[0], dtype=np.float64)     # 0

        out_h5 = save_sample_h5(sim_idx, params, mesh_vertices, tet_conn, tet_geom_idx,
                                field_on_mesh, time_values, nn_idx_ref, dist_ref)
        print("保存至:", out_h5)

        with open(log_path, "a") as lf:
            lf.write(f"{time.ctime()} | sim_{sim_idx:04d} | 成功 | 求解时间 {solve_time:.1f}s\n")
        summary_rows.append((sim_idx, solve_time, 0.0, 0.0))

        # ===== 内存清理（OOM 修复核心）：释放本仿真大数组 + 清除 COMSOL 解 =====
        try:
            del field_on_mesh, field_sequences
        except Exception:
            pass
        gc.collect()
        clear_solution(model)

    summary_csv = Path(OUTPUT_DIR) / "summary.csv"
    with open(summary_csv, "w") as f:
        f.write("sim_idx,solve_time_s,mean_match_distance,max_match_distance\n")
        for i, st, md, xd in summary_rows:
            f.write(f"{i},{st:.6f},{md:.12g},{xd:.12g}\n")
    print("全部完成，汇总文件:", summary_csv)
    client.clear()

if __name__ == "__main__":
    main()
