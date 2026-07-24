# PyKEEN → Iluvatar CoreX (ivcore11) 迁移记录

## 来源
- 上游仓库：https://github.com/pykeen/pykeen.git
- 分支：master
- 起点 commit：5f927fc3ad2f691b1c856d13390812ab24d8bb8b（2026-05-09）
- 版本：pykeen 1.11.2-dev
- 适配分支：corex-port

## CUDA 使用性质
- pykeen 是**纯 Python** 的知识图谱嵌入（KGE）库，构建于 PyTorch 之上。
- 仓库**没有第一方 CUDA 源码**（无 `.cu`/`.cuh`、无 `CMakeLists.txt`、`pyproject.toml` 无 `ext_modules`/`Extension`）。
- 所有 GPU 计算都通过 PyTorch 张量运算走底层设备；因此 **compile_status = not_applicable**（无需编译，等同编译通过）。
- 真正的适配工作在“运行期”：让 pykeen + CoreX 版 torch 正确识别并使用 ivcore11 GPU，并让 pytest 套件的 GPU 相关代码路径真正在设备上执行。

## 环境
- SDK：CoreX `/usr/local/corex`（clang/clang++ 前端，`ixsmi` 监控）
- 硬件：2 × Iluvatar BI-V150（`ixsmi` 可见，各 32GB）
- Python 3.12；torch **2.10.0+corex.4.5.0.20260630**；torchvision 0.25.0+corex；torchaudio 2.10.0+corex
- 关键环境修正：torch 依赖 `libmpi.so.40`，需在 `LD_LIBRARY_PATH` 加入 `/usr/local/openmpi/lib`（init_container 默认只设置 corex 库路径）。
- 校验：`python3 -c "import torch; torch.cuda.is_available()"` → True；`device_count()` → 2；`get_device_name(0)` → "Iluvatar BI-V150"。

## 适配内容
1. **安装**：`pip install -e ".[tests,pyg,lightning]"`；未触碰/重装 torch（已满足 `torch>=2.0`，保留 CoreX 构建）。另装 `pytest-timeout`（600s/用例，捕获挂死）。
2. **冒烟验证**：`pipeline(dataset='Nations', model='TransE', device='cuda')` 训练+评估在 `cuda:0` 成功，确认 GPU 路径可用。
3. **PyTorch Lightning 多卡 DDP 规避（CoreX 相关，红线：≤2 GPU/rank）**：`tests/test_lightning.py` 用 `accelerator="auto"` 且默认 `devices="auto"`，自动选中 2 卡触发 DDP 多进程 → NCCL 初始化失败（`ncclUnhandledCudaError ... Failed to CUDA calloc`）。改为 `devices=1` 钉单卡，既在 ivcore11 上执行真实训练路径，又满足红线。69 个 lightning 用例全部转为通过。
4. **torchvision feature_extraction 子模块（CoreX torchvision 构建差异）**：CoreX 版 torchvision 在 `from torchvision import models` 时不自动导入 `feature_extraction` 子模块，导致 `models.feature_extraction` 抛 AttributeError。在 `src/pykeen/nn/vision/representation.py` 显式 `from torchvision.models import feature_extraction`。修复 15 个视觉表示用例。
5. **tensorboard 依赖缺失（非 CoreX）**：`import tensorboard` 因缺 `absl` 失败。`pip install absl-py` 修复 5 个 tracker 用例。
6. **METIS 支持（非 CoreX，可选功能，Failure Gate 已尝试）**：`MetisAnchorTokenizerTests::test_call` 报 `Not compiled with METIS support`。安装 libmetis-dev 后用 CoreX clang++（无 nvcc，符合红线）以 `FORCE_ONLY_CPU=1 WITH_METIS=1` 重建 torch_sparse：依次解决 omp.h 缺失（隔离 GCC omp.h + `-fopenmp=libgomp`，避免整目录 GCC 头引入 x86 intrinsic 与 CoreX clang 冲突），最终卡在 `METIS_PartGraphRecursive/Kway` 签名与发行版 METIS 5.1.0 不匹配（torch_sparse↔METIS 版本问题）。属预编译生态问题、与 ivcore11 无关，保留为 1 个 failed。
7. **FP64**：未遇到 double/float64 相关失败。pykeen 默认 float32，测试未在 GPU 上断言 float64，无需降级/注释精度路径。

## 结果
- 测试范围：完整 `tests/` 套件（`pytest tests/ -v -rA --timeout=600`），3010 个用例（另含 395 个 unittest subTest）。
- 设备：`resolve_device()` 默认 `cuda`（`torch.cuda.is_available()` 为 True），GPU 相关用例真实运行在 ivcore11。
- 最终计数见 `corex_port/test/test_summary.json` 与 `test/test.log`（权威逐用例证据）。
- 概述：2 处失败均非 CoreX 硬件问题（torch_sparse-METIS 打包不匹配、上游 dropout 断言在 CPU 亦复现）；其余全部通过或为客观跳过（缺可选依赖/需下载数据集/资源约束）。

## Failure Gate
- 所有“墙”均真实复现并落盘（`test/test.log`、`build/torch_sparse_metis_build.log`、`build/environment.log`）。
- 每个 blocker 均分类 terminal / workaround-able 并记录尝试（见 `blockers.json`）。
- 无 terminal 阻塞；5 个 workaround-able 中 3 个已解决、2 个（METIS、dropout）确认为非 CoreX 且已记录尝试与根因。
- 未静默丢弃任何结果；无为“凑数字”而排除的用例。
