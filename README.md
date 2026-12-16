# SPAD 重建实验

编辑 [experiment.yaml](experiment.yaml)，然后直接在 IDE 中运行 [run.py](run.py)。
也可以从仓库根目录执行 `python ours/run.py`。入口无需命令行参数。

## 配置

- `mode` 选择 `single` 或 `batch`。
- `data.single_dir` 指向单帧目录，自动查找 `histogram_*`、`config_*` 和可选的 `depth_*` 文件。也可以用 `histogram`、`sensor_config`、`ground_truth` 指定文件。
- `data.batch_root` 指向包含 `fNNNN` 子目录的数据集。
- `data.output_dir` 指定结果目录。运行时保存解析后的 `experiment.yaml`，批处理续跑时会检查配置是否一致。更改实验参数后请使用新的输出目录。
- `levels` 选择 `prior`、`L0_raw`、`L0` 或 `L1` 至 `L6`。L4–L6 和 `prior` 需要单目先验。单帧可用 `data.prior` 指定已有的 bin 坐标数组。
- `fusion` 设置融合参数和设备。`use_strength: false` 可关闭强度权重。
- `prior` 设置 Depth Anything V2 或 ZipDepth 的源码、权重和缓存路径。相对路径以配置文件所在目录为基准。使用 ZipDepth 时需填写对应源码和权重路径。
- `batch.workers` 和 `batch.worker` 用于手动分配多个进程，编号从 0 开始。每个进程写独立的 CSV 和配置快照。

单帧输出每个等级的深度 `.npy`。批处理为每个等级保存 CSV，重启时跳过已完成的帧。

## 目录

- `core/config.py` 读取传感器配置并定义融合参数。
- `experiments/config.py` 加载实验 YAML、校验参数并保存配置快照。
- `core/preprocessing.py` 实现 Coates 校正和信号计数。
- `core/prior.py` 推理单目先验并标定到 bin 坐标。
- `core/alignment.py` 处理 FFT 相关与亚 bin 对齐。
- `core/fusion.py` 实现 PyTorch 融合。
- `core/depth.py` 处理滤波、峰位和深度转换。
- `core/metrics.py` 计算深度指标。
- `experiments/ablation.py` 定义消融等级。
- `experiments/batch.py` 处理批量分帧与断点续跑。

## 数值约定

默认保留旧版的 `N-1` 深度转换和循环 FFT 对齐。`depth_mode: center` 使用 TDC bin 中心。

先验标定使用激光高斯脉冲的标准差，按 TDC bin 宽度换算。L0 匹配滤波和信号计数窗口使用包含均匀抖动的等效标准差，计算方式为 `sqrt(sigma_laser^2 + jitter^2 / 12)` 后除以 TDC bin 时间宽度。L1–L6 融合后的平滑使用 `fusion.filter_sigma_bins`，单位为 bin，默认 5，可根据对齐残差调节。增大该值会加强平滑。此设置会改变与旧版的数值对照结果。

先验标定的滤波宽度为激光脉冲标准差乘以 `prior.filter_sigma_scale`，默认倍率为 2.0。

L5 使用四舍五入后的先验位移，匹配权重取先验窗口内的最大相关值。L6 还利用窗口细化位移。L3 搜索全部循环位移。

融合默认在可用时使用 CUDA，也可将 `fusion.device` 设为 `cpu` 或 `cuda`。尚未测量新旧实现的数值一致性。
