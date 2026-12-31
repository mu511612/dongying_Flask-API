# geothermal_model_DF.py
# 重构版适配：模型/网格/输出目录与样本数由环境变量 TF_MODEL_FILE / TF_MESH_FILE / TF_OUTPUT_DIR / TF_N 传入
# 由 geothermal_model.py 适配 DF（登州路 DF 采灌场）：
#   1. 模型文件换成 DF 1.1.mph
#   2. 井的数量不同：3 口生产井 + 3 口注入井（共 6 口），ONE 为 10+10
#   3. 井的位置不同（已内置于 DF 1.1.mph 几何中，脚本按井名引用，无需改坐标）
#   4. 流动驱动参数不同：DF 用水头梯度 deltaH（ONE 脚本遗留的 dp_dz 在 DF 中不存在）
#   5. DF 无独立 .mphtxt 网格文件，脚本运行时自动从 COMSOL 导出网格
#
# 速率范围：15-35 kg/s，步长 2；注入温度 T_inj ∈ [288.15, 298.15] K（293.15±5）

"""DF 站（7 维静态特征：3 生产 + 3 注入）COMSOL 离线批量仿真适配器（MPh）。"""
import os
import re
import sys
import time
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
MODEL_FILE = os.environ["TF_MODEL_FILE"]
OUTPUT_DIR = os.environ["TF_OUTPUT_DIR"]
MESH_FILE = os.environ["TF_MESH_FILE"]
DATA_EXPORT_FILE = str(Path(OUTPUT_DIR) / "data_export.txt")
DATA_EXPORT_TAG = "dataDF"       # 全新导出节点，避免与 DF 模型内置 data1/2/3 冲突
MESH_EXPORT_TAG = "meshDF"       # 全新网格导出节点
COMSOL_PORT = 2041
N_SIMULATIONS = int(os.environ.get("TF_N", "1"))
RANDOM_SEED = 42

FIELD_NAMES = ["p", "T", "dl.u", "dl.v", "dl.w"]
N_FIELDS = len(FIELD_NAMES)

# 井定义 —— DF：3 生产 + 3 注入（C=采/生产，G=灌/注入）
PRODUCTION_WELLS = [
    "pump_XDC1", "pump_XDC3", "pump_XDC4",
]
INJECTION_WELLS = [
    "pump_XDG1", "pump_XDG3", "pump_XDG4",
]
ALL_WELLS = PRODUCTION_WELLS + INJECTION_WELLS
N_PROD = len(PRODUCTION_WELLS)
N_INJ = len(INJECTION_WELLS)

# 速率范围：15-35 kg/s，步长 2
RATE_OPTIONS = np.arange(15, 36, 2, dtype=float)   # 15,17,19,...,35

# DF 物理常量：地温梯度、水头梯度、地表温度、井半径
STATIC_PARAMS = {
    "delta_Tz": 0.035,       # 地温梯度 [K/m]
    "deltaH": 1,             # 水头梯度 [mm/m]（DF 用，替代 ONE 的 dp_dz）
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

        # 初始每口注入井 15 kg/s
        inj = np.full(N_INJ, 15.0)
        remain = total_prod - N_INJ * 15.0

        # 以 2 kg/s 为步长，随机挑选未达上限的注入井加注
        n2 = int(remain // 2)
        for _ in range(n2):
            available = [i for i in range(N_INJ) if inj[i] < 35.0]
            if not available:
                break
            inj[rng.choice(available)] += 2.0

        # 处理可能残留的 1 kg/s（奇数额外补足）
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
            model.parameter(wname, f"{params[wname]}[kg/s]")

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
    all_datasets = [str(t) for t in java.result().dataset().tags()]
    if all_datasets:
        node.set("data", all_datasets[0])

    # 显式设置关键导出选项，保证与 ONE 一致的输出格式（含表头/坐标/逗号分隔）
    node.set("exporttype", "text")
    node.set("struct", "spreadsheet")
    node.set("header", "on")
    node.set("includecoords", "on")
    node.set("fullprec", "off")
    node.set("separator", ",")
    node.set("filename", data_file)

    # 显式指定要导出的 5 个场量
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
    """导出网格为 mphtxt（DF 无独立网格文件，从 mph 导出）。"""
    java = model.java
    existing_tags = [str(t) for t in java.result().export().tags()]
    if export_tag not in existing_tags:
        print(f"创建网格导出节点 {export_tag}")
        java.result().export().create(export_tag, "Mesh")

    node = java.result().export(export_tag)
    node.set("type3D", "mphascii")          # COMSOL 文本网格文件 (*.mphtxt)
    node.set("filename", mesh_file)
    node.set("alwaysask", "off")
    node.run()
    print(f"网格已导出: {mesh_file}")

def run_data_export(model, export_tag: str):
    """运行数据导出节点，写出 data_export 文本文件。"""
    model.java.result().export(export_tag).run()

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

    # 1. 从头部注释行解析时间值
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

    # 2. 定位数值数据起始行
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

    # 3. 读取数值数据（CSV格式）
    import io
    data_str = "\n".join(lines[numeric_start:])
    try:
        data = np.loadtxt(io.StringIO(data_str), delimiter=',', dtype=np.float64)
    except:
        data = np.genfromtxt(io.StringIO(data_str), delimiter=None, dtype=np.float64)

    if data.ndim == 1:
        data = data[np.newaxis, :]

    n_nodes, n_cols = data.shape
    vertices = data[:, :3].astype(np.float64)

    expr_cols = n_cols - 3
    if expr_cols % expected_fields != 0:
        raise RuntimeError(f"表达式列数 {expr_cols} 不能整除场量数 {expected_fields}")
    n_time_steps = expr_cols // expected_fields
    print(f"检测到时间步数: {n_time_steps}")

    # 4. 验证或生成时间值
    if time_values is not None:
        if len(time_values) != n_time_steps:
            print(f"警告: 解析到的时间值数量 ({len(time_values)}) 与数据块时间步数 ({n_time_steps}) 不一致，将使用索引作为时间")
            time_values = np.arange(n_time_steps, dtype=np.float64)
    else:
        time_values = np.arange(n_time_steps, dtype=np.float64)

    # 5. 重塑数据 (nodes, time, fields) -> (time, fields, nodes)
    expr_data = data[:, 3:]
    expr_data = expr_data.reshape(n_nodes, n_time_steps, expected_fields)
    field_sequences = np.transpose(expr_data, (1, 2, 0)).astype(np.float32)

    return vertices, field_sequences, time_values

# ============================================================
# 网格解析（与原相同）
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
# 保存样本（包含 time_values）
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
    print("运行 DF 版脚本（3 生产井 + 3 注入井，速率范围 15-35 kg/s）")
    print("COMSOL 模型:", MODEL_FILE)
    print("导出文件:", DATA_EXPORT_FILE)
    print("仿真次数:", N_SIMULATIONS)

    # 1. 生成样本
    samples = build_lhs_samples(N_SIMULATIONS, RANDOM_SEED)
    param_csv = Path(OUTPUT_DIR) / "parameter_table.csv"
    with open(param_csv, "w") as f:
        f.write("sim_idx," + ",".join(VARIABLE_NAMES) + "\n")
        for i in range(N_SIMULATIONS):
            row = [str(float(samples[name][i])) for name in VARIABLE_NAMES]
            f.write(f"{i}," + ",".join(row) + "\n")
    print("参数表保存至:", param_csv)

    # 2. 连接 COMSOL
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

    # 3. 导出网格（DF 无独立 mphtxt，运行时从 mph 导出）
    if not os.path.exists(MESH_FILE):
        print("\n未找到网格文件，从 COMSOL 导出网格...")
        ensure_mesh_export(model, MESH_EXPORT_TAG, MESH_FILE)
    print("\n解析网格...")
    mesh_vertices, tet_conn, tet_geom_idx = parse_mphtxt_mesh(MESH_FILE)
    print(f"网格顶点数: {mesh_vertices.shape[0]}, 四面体数: {tet_conn.shape[0]}")

    # 4. 确保导出节点
    ensure_data_export(model, DATA_EXPORT_TAG, DATA_EXPORT_FILE, FIELD_NAMES)

    done = completed_indices()
    if done:
        print(f"已完成 {len(done)} 个仿真，跳过: {sorted(done)}")

    log_path = Path(OUTPUT_DIR) / "logs" / "run_log.txt"
    summary_rows = []
    tree = None
    nn_idx_ref = None
    dist_ref = None

    # 5. 主循环
    for sim_idx in range(N_SIMULATIONS):
        if sim_idx in done:
            continue
        print(f"\n{'='*60}\n仿真 {sim_idx+1}/{N_SIMULATIONS} (索引 {sim_idx})\n{'='*60}")

        params = {name: float(samples[name][sim_idx]) for name in VARIABLE_NAMES}
        set_global_parameters(model, params)

        # 求解前删除旧导出文件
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

        # 导出数据
        print(f"运行导出 {DATA_EXPORT_TAG}...")
        try:
            run_data_export(model, DATA_EXPORT_TAG)
        except Exception as e:
            print(f"导出失败: {e}")
            continue

        if not os.path.exists(DATA_EXPORT_FILE):
            print(f"错误：导出文件未生成")
            continue
        print(f"导出文件大小: {os.path.getsize(DATA_EXPORT_FILE)} 字节")

        # 解析导出文件（同时获得真实时间值）
        try:
            vertices_data, field_sequences, time_values = parse_data_export(DATA_EXPORT_FILE, N_FIELDS, return_times=True)
        except Exception as e:
            print(f"解析导出文件失败: {e}")
            try:
                with open(DATA_EXPORT_FILE, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                    print("文件前 2000 字符:\n", content[:2000])
            except:
                pass
            continue

        n_ts = field_sequences.shape[0]
        print(f"导出数据: 时间步 {n_ts}, 场量 {field_sequences.shape[1]}, 节点 {field_sequences.shape[2]}")
        print(f"时间值范围: {time_values[0]} ~ {time_values[-1]} 年")

        # 对齐网格（所有仿真共享同一网格，仅首次构建 KDTree）
        if tree is None:
            print("构建 KDTree 进行网格对齐...")
            tree = cKDTree(vertices_data)
            dist_ref, nn_idx_ref = tree.query(mesh_vertices, k=1)
            print(f"对齐距离: 均值={dist_ref.mean():.6g}, 最大={dist_ref.max():.6g}")

        field_on_mesh = field_sequences[:, :, nn_idx_ref]   # (time, fields, nodes)

        # 保存结果
        out_h5 = save_sample_h5(sim_idx, params, mesh_vertices, tet_conn, tet_geom_idx,
                                field_on_mesh, time_values, nn_idx_ref, dist_ref)
        print("保存至:", out_h5)

        with open(log_path, "a") as lf:
            lf.write(f"{time.ctime()} | sim_{sim_idx:04d} | 成功 | 求解时间 {solve_time:.1f}s\n")
        summary_rows.append((sim_idx, solve_time, float(dist_ref.mean()), float(dist_ref.max())))

    # 6. 汇总
    summary_csv = Path(OUTPUT_DIR) / "summary.csv"
    with open(summary_csv, "w") as f:
        f.write("sim_idx,solve_time_s,mean_match_distance,max_match_distance\n")
        for i, st, md, xd in summary_rows:
            f.write(f"{i},{st:.6f},{md:.12g},{xd:.12g}\n")
    print("全部完成，汇总文件:", summary_csv)
    client.clear()

if __name__ == "__main__":
    main()
