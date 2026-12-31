
Windows: 运行 deployment/install.bat，随后 deployment/start.bat，浏览器访问 http://127.0.0.1:4605。停止前先在界面停止预测，再在启动窗口 Ctrl+C。

在线平台只提供代理模型预测，不包含 COMSOL 数值模拟的 API 与前端模块。离线 COMSOL 批量仿真脚本仍保留在 simulation/region_adapters/（需自行安装 COMSOL 6.3 及许可证；用环境变量 TF_MODEL_FILE / TF_MESH_FILE / TF_OUTPUT_DIR / TF_N 指定模型、网格、输出目录与样本数，目录约定见 simulation/simulation_manager.py）。COMSOL 模式为原始 LHS 批量采样，不是任意单工况求解。

API 提供预测接口：/api/start_prediction、/api/stop_prediction、/api/switch_region、/api/get_wells/<region>、/api/stream_raw_data(_v2)、/api/health、/api/metrics。仅本机单用户使用。预测 SSE 为有限内存队列，尚无持久化任务恢复。

原训练和转换脚本保留在 training 与 data_processing，默认数据目录见下文。模型初始10帧策略、静水压系数、流量近似和网络不变。尚未验证物理精度。

测试：在 ThermalFlowPlatform 根目录运行 python -m unittest discover -s tests。Docker 必须从包含 main.py 的 ThermalFlowPlatform/ 目录执行 docker build -f deployment/Dockerfile -t thermalflow .，仅代理服务。

## 数据与部署说明

- 离线仿真网格约定：ONE 必须提供 MPHTXT；DF、JH 在网格缺失时由适配器通过 COMSOL 导出；FS 从首次求解的数据导出坐标获取网格，不要求预先提供 MPHTXT。实际导出仍需验证 MPH 模型。
- 原始 HDF5 已置于 `data_processing/转换前/<站>/samples/`（各站 100 个），转换后 MAT 已置于 `data_processing/转换后/`（12 个）；也可用 `--samples-dir` 指定其它目录，MAT 默认输出到 `data_processing/转换后/`。
- 从 ThermalFlowPlatform 运行 `python -m data_processing.h5_to_routeA_df_mat`（默认读 `data_processing/转换前/DF/samples`），或加 `--samples-dir <目录>` 指定输入；压力和速度脚本同理，也支持直接执行脚本。
- 训练支持 `--data-root`、`--data-file`、`--n-static`；例如 `python -m training.model2 --data-root data_processing/转换后 --data-file df_16x16x16_913.mat --n-static 7`。实验权重与评估结果见 `experiments/`。
- COMSOL 环境（.venv-comsol）默认只安装离线仿真/转换所需的求解依赖（numpy/scipy/h5py/mph/jpype1）；训练另建环境并安装 `environments/requirements-training.txt`（原 CUDA 依赖，需匹配硬件）。
- Docker：先 `cd ThermalFlowPlatform`（若已在该目录则无需执行），再 `docker build -f deployment/Dockerfile -t thermalflow .`。仅代理服务。
- Windows stop.bat 为操作提示（在启动窗口 Ctrl+C 停止服务）。
