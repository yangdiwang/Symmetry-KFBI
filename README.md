# Symmetry-KFBI

基于 NURBS 界面的二维、三维 KFBI 数值实验仓库，包含 Laplace 边值问题、
传输问题、形状优化、回归测试和性能基准。

## 主要入口

| 程序 | 用途 |
| --- | --- |
| `industrial_nurbs_gallery_3d` | 构建并检查[轴套、U 形支架、法兰和叶轮](examples/industrial_nurbs/README.md)的原生 NURBS 曲面，导出几何数据供可视化使用。 |
| `kfbi_trace93_study_3d` | Python93 对照：实心圆柱、L 柱和 U 柱，独立 analysis 参数密度及 P3 Spread / P2 Restrict。 |
| `kfbi_topology_affine_exterior_trace_3d` | topology-affine 基准：Neumann Q27-cover3 值迹、Dirichlet Q64-cover4 法向迹。 |
| `kfbi_trace_first_study_3d` | 圆环 trace-first 资源复用与事件规则对照。 |
| `neumann_exterior_zero_trace_3d` | 通用三维 Neumann / Dirichlet-normal 对照入口。 |
| `neumann_exterior_trace_lshape_2d` | 二维 L 形 NURBS same-parameter Cauchy jet。 |
| `neumann_harmonic_jet_python_compatible_2d`、`dirichlet_harmonic_jet_python_compatible_2d` | 二维密度自由度、Spread / Restrict 和边值格式比较。 |
| `shape_opt_transmission_2d`、`transmission_center_perturb_2d` | 二维传输问题、形状优化和中心扰动实验。 |

Trace93 与旧圆环、空心圆柱使用不同的几何及离散配置；各自的结果应按算例配置解读。
Trace93 的已完成验证和已知限制见[数值报告](docs/Trace93_Numerical_Report_20260909.md)。

## 构建与测试

需要 CMake 3.20+、C++17 编译器和 Eigen 3.4。CMake 优先使用本地 Eigen，
找不到时下载固定的 3.4.0 版本。三维默认开启，还需要 CGAL 5.6+ 及其
Boost、GMP、MPFR 依赖；zFFT 源码位于 `third_party/zfft/`。

Ubuntu 24.04：

```bash
sudo apt-get install -y cmake ninja-build g++ libeigen3-dev libcgal-dev libgmp-dev libmpfr-dev
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

Windows 可用 vcpkg 安装依赖，并使用与依赖一致的编译器：

```powershell
vcpkg install eigen3:x64-windows cgal:x64-windows
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=C:/path/to/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release --parallel 2
ctest --test-dir build -C Release --output-on-failure
```

只构建二维时，在配置命令中添加 `-DKFBIM_BUILD_3D=OFF`。
算例、基准和测试分别由 `KFBIM_BUILD_APPS`、`KFBIM_BUILD_BENCHMARKS`、
`BUILD_TESTING` 控制；实验性三维路线通过 `KFBIM_BUILD_EXPERIMENTAL_3D=ON`
显式启用。完整选项见[仓库布局](docs/architecture/README.md)。

生成的程序位于 `build/apps/`；Visual Studio 等多配置生成器在其下增加
`Release/` 或 `Debug/`，Windows 可执行文件带 `.exe` 后缀。

## 运行

```bash
./build/apps/neumann_exterior_trace_lshape_2d 24
./build/apps/kfbi_topology_affine_exterior_trace_3d all 32
./build/apps/shape_opt_transmission_2d --N 24 --iters 1
```

Trace93 可直接运行，显式设置算例、网格和独立输出目录：

```bash
./build/apps/kfbi_trace93_study_3d --geometry l --N 32 --bvp both \
  --transform rotate --policy trace --event-mode python93 --output output/trace93_l_N32
```

算法与配置见 [Trace93 说明](docs/Trace93_Algorithm_Alignment_20260909.md)，
既有验证范围见[数值报告](docs/Trace93_Numerical_Report_20260909.md)。
认证求交和完整 PDE 求解可能耗时较长；历史报告不表示新运行已经完成。

Python 绘图依赖与入口：

```bash
python -m pip install -r requirements.txt
python scripts/visualization/visualize_shape_opt_2d.py output/shape_opt_transmission_2d
python scripts/visualization/visualize_transmission_center_perturb_2d.py output/transmission_center_perturb_2d
```

## 目录与资料

| 目录 | 内容 |
| --- | --- |
| `include/kfbim/`、`src/` | 公开头文件与核心实现。 |
| `src/support/` | 算例、测试和基准共享的内部算法与诊断。 |
| `apps/`、`benchmarks/`、`tests/` | 程序入口、性能基准和回归测试。 |
| [`examples/industrial_nurbs/`](examples/industrial_nurbs/README.md) | 四个工业模型的独立构建配置、几何检查与[模型预览](examples/industrial_nurbs/previews/overview.png)。 |
| `scripts/` | 验证、报告和可视化工具。 |
| `docs/` | 保留的算法、实现与验证说明。 |
| `third_party/` | 随仓库分发的依赖，许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。 |

- Trace93：[算法与代码索引](docs/Trace93_Algorithm_Alignment_20260909.md)、[数值报告](docs/Trace93_Numerical_Report_20260909.md)。
- Trace-first 圆环：[实现说明](docs/TraceFirst_Implementation_20260909.md)、[数值报告](docs/TraceFirst_Numerical_Report_20260909.md)。
- Topology-affine：[基线约定](docs/KFBI3D_Baseline_Integration_Policy.md)、[实现状态](docs/KFBI3D_Topology_Affine_Implementation.md)。
- 原生端点认证：[算法](docs/KFBI3D_Native_Endpoint_Algorithm_20260907.md)、[当前实现与限制](docs/KFBI3D_Native_Endpoint_Implementation_20260907.md)。
- 其他三维路径：[最近点延拓](docs/KFBI3D_Closest_Point_Extension_20260907.md)、[Spread / Restrict 资源复用](docs/KFBI3D_Spread_Restrict_ResourceReuse_Implementation_20260908.md)。
- 二维 Cauchy jet：[NSP-CJ](docs/nsp_cj_2d.md)、[ALS-CJ](docs/als_cj_2d.md)。
- [目录职责与构建开关](docs/architecture/README.md)。

构建目录 `build/`、`build-*/` 和运行输出 `output/` 不提交到 Git。
历史三维算例脚本、参考数据、运行记录、计划和旧路径迁移表可从 Git 历史查阅。
