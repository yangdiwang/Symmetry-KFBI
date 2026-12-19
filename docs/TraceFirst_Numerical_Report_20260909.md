# Trace-first C++ 数值报告（2026-09-09）

归档说明（2026-10-31）：原三维算例目录已从当前工作区移除。本文涉及的历史脚本、配置和原始结果链接固定到 `8049552` 提交；历史数值记录不代表当前工作区的新运行结果。

## 1. 结论与证据范围

本轮默认方案 `trace / extended / event-mode all / grid-lines on` 已完成旋转圆环的 Neumann、Dirichlet 两类问题，网格为 N=32、64。四组 GMRES 均收敛，几何准备均无未认证候选边，也无解析标签核验不一致。

| 问题 | N=32 域内最大误差 | N=64 域内最大误差 | 32→64 观测阶 | GMRES，32→64 |
|---|---:|---:|---:|---:|
| Neumann | 1.147212530672e-3 | 8.224600829454e-5 | 3.802043 | 19→18 |
| Dirichlet | 1.681273765829e-4 | 3.672979220815e-5 | 2.194532 | 14→13 |

这些是**同一对网格得到的观测阶**，不是已确认的渐近收敛阶；本轮没有运行 N=128。Neumann 在此区间表现出较高观测阶，不能由此宣称一般四阶。Dirichlet 的域内最大误差在此区间达到略高于二阶的下降速度，但仍有未受投影方程直接控制的完整外迹和局部 tubular 投影诊断，详见第 4 节。

本报告只读取已完成结果，没有为编写报告额外运行 PDE。主记录中的基底 Git revision 为 `1ff60b20c21183ea85b3fccf493d480f6b28f512`，同时 `dirty=true`：实际测试包括本轮工作区修改，不能仅凭该提交号重建全部修改。

### 1.1 原始记录

| 记录 | 用途 | 状态 |
|---|---|---|
| [默认 all-event，N32/64](https://github.com/yangdiwang/Symmetry-KFBI/blob/80495520e53ea14c16bacd88d6be1aa310111c09/tests/cases/trace_first_3d/results/all32_64_final_20260909/summary.json) | 本报告主结果 | 两层进程退出码 0，无超时，四组 GMRES 收敛 |
| [本地 Python 事件规则，N32](https://github.com/yangdiwang/Symmetry-KFBI/blob/80495520e53ea14c16bacd88d6be1aa310111c09/tests/cases/trace_first_3d/results/python32_cache_v2_20260909/summary.json) | Python 配置对照，含缓存 A/B | 已完成 |
| [本地 Python 事件规则，N64](https://github.com/yangdiwang/Symmetry-KFBI/blob/80495520e53ea14c16bacd88d6be1aa310111c09/tests/cases/trace_first_3d/results/python64_certfix_20260909/summary.json) | 修复后的完整 N64 对照 | 已完成 |
| [默认 all-event，N64，整线关闭](https://github.com/yangdiwang/Symmetry-KFBI/blob/80495520e53ea14c16bacd88d6be1aa310111c09/tests/cases/trace_first_3d/results/all64_edges_final_20260909/summary.json) | 独立逐边求交对照 | 已完成 |
| [Python 包内历史记录](https://github.com/yangdiwang/Symmetry-KFBI/blob/80495520e53ea14c16bacd88d6be1aa310111c09/tests/cases/trace_first_3d/python_reference_rotate.json) | 用户提供代码包中的既有基准 | `from_archive=true`，并非本轮重新运行 Python |

主 summary 与四个对应 `N32/N64/{neumann,dirichlet}/result.json` 已逐字段核对一致；summary 额外增加的 `observed_order` 是由两个网格层的域内最大误差计算出的派生值。

## 2. 算例、离散与自由度

本次对象是**圆环 torus，不是空心直圆柱**：大半径 0.46、小半径 0.18；16 张精确有理双二次 NURBS patch，每张 3×3 控制点。几何没有升成双三次；独立密度空间才是非有理双三次 B 样条。刚体变换为 `Rz(13°) Ry(-11°) Rx(17°)`，无平移。网格为 `[-1,1]^3`，`h=2/N`。

方程为调和制造解的 Laplace 问题。值、梯度和高阶 jump jet 解析计算；Neumann 未知密度为值跳跃，Dirichlet 未知密度为法向导跳跃。二者按 `c=cp+Zy` 进行仿射分解，当前圆环的 `cp=0`。未知密度不通过样本拟合获得。完整公式和代码索引见 [实现说明](TraceFirst_Implementation_20260909.md) 与 [算例配置](https://github.com/yangdiwang/Symmetry-KFBI/blob/80495520e53ea14c16bacd88d6be1aa310111c09/tests/cases/trace_first_3d/results/all32_64_final_20260909/case.json)。

Restrict 为 Neumann Q27-cover3、Dirichlet Q64-cover4；均使用 3+3 法向样本及 extended tubular P2，Spread 使用 P3。GMRES 相对容差 `2e-10`，restart=100，最多 1000 次内迭代。运行器对子进程设置 `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`；没有采集足以支持跨平台性能归一化的硬件、负载与频率记录。

| N | h | 每 patch 密度分析区间 | Python 原始系数 | 方形 carrier 原始坐标 | carrier C0 坐标 | D 最终 DOF | N 最终 DOF | 外迹点 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 32 | 0.0625 | 4×2 | 560 | 784 | 576 | 240 | 239 | 2048 |
| 64 | 0.03125 | 8×4 | 1232 | 1936 | 1600 | 720 | 719 | 8192 |

carrier 是精确插结嵌入后的表示坐标，不是额外 GMRES 未知量。不能从不同表示阶段的表列中直接相减，声称那就是某一种物理约束消耗的 DOF。对于原始 Python 分析空间，周期 C0/C1 合计减少 320 个（N=32）或 512 个（N=64）独立方向；Neumann 再去掉一个面积均值方向。此次输出没有把 C0 和 C1 的秩分别拆开统计。

外迹点为每个密度单元 4×4 Gauss 点，始终严格多于未知 DOF。D 的点数/DOF 为 8.5333、11.3778；N 分别为 8.5690、11.3936。

| 检查 | N=32 | N=64 |
|---|---:|---:|
| C0 精确嵌入最大差异 | 3.330669e-16 | 2.220446e-16 |
| Neumann 均值零空间残差 | 2.206351e-17 | 1.555830e-17 |
| Gram Cholesky 主元比，N | 0.378776 | 0.324743 |
| Gram Cholesky 主元比，D | 0.379165 | 0.322941 |

主元比仅是分解诊断，不是矩阵完整条件数。这里采用圆环 atlas 的可分离周期 C0/C1，并非通用 C0 特征棱边或 vertex 相容性算法的数值验证。

## 3. 误差与 32→64 观测收敛阶

所有观测阶均按 `p=log(E32/E64)/log(2)` 计算。`interior_l2` 实际是内部网格点上的 RMS：`sqrt(sum(error²)/内部点数)`。`density_l2` 是面积权重归一化 RMS：`sqrt(sum(w*error²)/sum(w))`。它们不是未归一化积分 L2 范数。

密度误差只在本地外迹 Gauss 点上评价：Neumann 与精确值迹比较，Dirichlet 与精确法向导比较。本地未重新生成 Python 的独立非 Gauss 验证点误差、best-approximation 误差或 feature-edge/vertex 分区误差。

### 3.1 Neumann

| 误差指标 | N=32 | N=64 | 缩小倍数 | 观测阶 |
|---|---:|---:|---:|---:|
| 域内最大误差 | 1.147212530672e-3 | 8.224600829454e-5 | 13.94855 | 3.802043 |
| 域内 RMS | 6.700385862039e-4 | 2.224196054132e-5 | 30.12498 | 4.912888 |
| 密度最大误差 | 1.952400740153e-3 | 1.200078871736e-4 | 16.26894 | 4.024048 |
| 密度面积 RMS | 7.325444246832e-4 | 2.575834565432e-5 | 28.43911 | 4.829804 |

### 3.2 Dirichlet

| 误差指标 | N=32 | N=64 | 缩小倍数 | 观测阶 |
|---|---:|---:|---:|---:|
| 域内最大误差 | 1.681273765829e-4 | 3.672979220815e-5 | 4.57741 | 2.194532 |
| 域内 RMS | 3.354111962171e-5 | 4.672900188207e-6 | 7.17780 | 2.843541 |
| 密度最大误差 | 9.912655613931e-3 | 1.674264109622e-3 | 5.92060 | 2.565744 |
| 密度面积 RMS | 2.366617006986e-3 | 2.737808314698e-4 | 8.64420 | 3.111733 |

这组试验没有出现上述四种误差中观测阶明显低于 2 的情形。但比较“最差问题”必须指定指标：域内最大误差是 Neumann 更大，而密度误差是 Dirichlet 更大；两种密度对应不同物理量，不能把其绝对值当成同一量纲精度的唯一排序。

### 3.3 最大误差的位置

| 问题 | N | 最大误差 | 世界坐标 (x,y,z) | 网格节点 ID |
|---|---:|---:|---|---:|
| Neumann | 32 | 1.147212530672e-3 | (0.25, 0.5, 0.25) | 22592 |
| Neumann | 64 | 8.224600829454e-5 | (0.40625, 0.03125, 0.25) | 171190 |
| Dirichlet | 32 | 1.681273765829e-4 | (0.5, 0.0625, 0.25) | 22365 |
| Dirichlet | 64 | 3.672979220815e-5 | (0.53125, 0, 0.21875) | 166904 |

这些是已记录的最大值点，不是误差热点区域的完整统计。本轮没有输出误差距界面分层或邻接 patch 分布，因此不能仅凭一个坐标把误差归因到某条接缝、最近点迭代或某个单一事件。

## 4. GMRES、完整外迹与未消除的诊断

### 4.1 迭代和真实投影残差

真实投影相对残差在恢复最终 `c=cp+Zy` 与完整已知部分之后重新计算，并非只抄 GMRES 内部估计。

| 问题 | N | GMRES 内迭代数 | 真实投影相对残差 | 收敛标志 | Poisson 调用数 |
|---|---:|---:|---:|---|---:|
| Neumann | 32 | 19 | 1.971345687661e-10 | true | 25 |
| Neumann | 64 | 18 | 1.179824915908e-10 | true | 24 |
| Dirichlet | 32 | 14 | 2.995913517721e-11 | true | 19 |
| Dirichlet | 64 | 13 | 9.128676483756e-11 | true | 18 |

Poisson 调用还包括仿射右端、恢复和额外诊断；Neumann 包含常跳跃探针，不能把 Poisson 次数直接当成 GMRES 次数。

### 4.2 完整未投影外迹

Neumann 主方程控制的是投影后的外部值迹，Dirichlet 控制的是投影后的外部法向迹。下表同时给出两种完整外迹；`active_trace_weighted_l2` 是主外迹的 `sqrt(sum(w*t²))`，**没有除以面积**，不要与第 3 节密度 RMS 混用。

| 问题 | N | 完整外部值迹最大值 | 完整外部法向迹最大值 | 主外迹加权 L2 | 投影泄漏比 |
|---|---:|---:|---:|---:|---:|
| Neumann | 32 | 7.113922957491e-4 | 3.535010784082e-2 | 2.398127048371e-4 | 约 1 |
| Neumann | 64 | 5.666641475085e-5 | 3.250487351564e-3 | 1.515014623017e-5 | 约 1 |
| Dirichlet | 32 | 3.893165052876e-4 | 1.024909699587e-2 | 2.800972634676e-3 | 约 1 |
| Dirichlet | 64 | 6.057242996443e-5 | 2.087539909187e-3 | 5.094547399340e-4 | 约 1 |

| 32→64 外迹观测阶 | Neumann | Dirichlet |
|---|---:|---:|
| 完整外部值迹最大值 | 3.650080 | 2.684210 |
| 完整外部法向迹最大值 | 3.442987 | 2.295621 |
| 主外迹加权 L2 | 3.984504 | 2.458902 |

泄漏比为 `||W^(1/2)(t-BZ*Pi(t))|| / ||W^(1/2)t||`。投影方程已使可表示分量很小，所以剩余外迹几乎全处于其正交补，比例接近 1；这不是“误差等于 100%”，也不能用投影残差 `1e-10` 声称完整外迹同样达到 `1e-10`。例如 D/N64 的完整法向迹最大值仍约 `2.09e-3`，显著大于其投影残差。

### 4.3 局部 tubular 投影不是全部达标

| 问题 | N | 未满足投影迭代停止条件的评价次数 | 最大几何投影残差 | support_paths_certified |
|---|---:|---:|---:|---|
| Neumann | 32 | 1480 | 3.826671130501e-8 | false |
| Neumann | 64 | 0 | 1.341606980750e-13 | false |
| Dirichlet | 32 | 19169 | 3.023655932547e-4 | false |
| Dirichlet | 64 | 3910 | 3.820875483689e-10 | false |

当前局部投影上限为 20 步，以参数步长 `2e-12` 作为停止阈值。表中 `projection_not_converged` 是评价调用次数，不是独立网格节点数、交点数或失败外迹点数；其判断也不等同于“投影残差超过 2e-12”。代码仍记录并使用可返回的结果，只有非有限/奇异情况抛错。这一限制真实存在，尤其 D/N32，不能用最终 PDE 收敛掩盖。

上述投影残差与 Python 历史对照接近，说明本地复现了该局部评价策略，也同时继承了其局限。`support_paths_certified=false` 则表示默认 trace-first Restrict 没有完整路径分支认证；Spread 的全部网格事件认证成功并不自动替代这项证明。

Neumann 常跳跃探针 `J0=1,J1=0` 的内部指示函数误差为 N32 `2.025934e-15`、N64 `1.582849e-14`；外部值迹误差分别为 `2.109424e-15`、`1.509903e-14`。Dirichlet 对此探针记录 `constant_jump_checked=false`，其数值字段 0 不代表已通过同一种探针。

## 5. 几何复用、事件认证与 N64 故障修复

### 5.1 默认整线复用的实际工作量

数据来自主运行 [N32 geometry.json](https://github.com/yangdiwang/Symmetry-KFBI/blob/80495520e53ea14c16bacd88d6be1aa310111c09/tests/cases/trace_first_3d/results/all32_64_final_20260909/N32/geometry.json) 与 [N64 geometry.json](https://github.com/yangdiwang/Symmetry-KFBI/blob/80495520e53ea14c16bacd88d6be1aa310111c09/tests/cases/trace_first_3d/results/all32_64_final_20260909/N64/geometry.json)。

| 指标 | N=32 | N=64 |
|---|---:|---:|
| 候选短网格边数 | 3614 | 14078 |
| 实际整线查询数 | 632 | 2396 |
| 接受的整线结果 | 632 / 632，100% | 2396 / 2396，100% |
| 复用得到的短边记录 | 3614 | 14078 |
| 额外直接短边查询 / 整线回退 | 0 / 0 | 0 / 0 |
| 完整认证横截事件 | 1244 | 4928 |
| 多交点短边 / 偶数穿越短边 | 2 / 2 | 4 / 4 |
| 未认证边 / 未解析候选 | 0 / 0 | 0 / 0 |
| 标签核验不一致 / 歧义 parity | 0 / 0 | 0 / 0 |
| targeted retry | 0 | 0 |
| 几何候选单元处理数 | 2424 | 9690 |
| 细分盒处理数 | 9880 | 36854 |
| Newton 尝试 / 总迭代 | 6644 / 119637 | 25386 / 459061 |
| terminal 证书盒数 | 592 | 1910 |

相对于逐短边各查询一次，几何查询数量分别由 3614 降到 632、14078 降到 2396，即减少约 82.51%、82.98%。这是可直接核实的调用数下降，不等于同等比例的整体加速；整线与短边的单次查询工作量也不相同。

### 5.2 关闭整线复用的 N64 对照

关闭复用的 [N64 几何记录](https://github.com/yangdiwang/Symmetry-KFBI/blob/80495520e53ea14c16bacd88d6be1aa310111c09/tests/cases/trace_first_3d/results/all64_edges_final_20260909/N64/geometry.json) 和 [完整结果](https://github.com/yangdiwang/Symmetry-KFBI/blob/80495520e53ea14c16bacd88d6be1aa310111c09/tests/cases/trace_first_3d/results/all64_edges_final_20260909/summary.json) 均已完成。其 N/D 域内与密度误差、GMRES 次数、真实投影残差、完整外迹及最大误差坐标与默认 N64 记录一致。

| 指标 | 整线 on | 整线 off |
|---|---:|---:|
| 整线查询 | 2396 | 0 |
| 直接短边查询 | 0 | 14078 |
| 完整认证事件 | 4928 | 4928 |
| 未认证边 / targeted retry | 0 / 0 | 0 / 0 |
| 候选单元处理 | 9690 | 21060 |
| 细分盒处理 | 36854 | 105768 |
| Newton 尝试 | 25386 | 68338 |
| Newton 总迭代 | 459061 | 1291164 |
| terminal 证书盒 | 1910 | 4924 |
| 求交累计时间，秒 | 5.290420 | 15.141440 |
| domain 总时间，秒 | 6.135425 | 16.082964 |
| 共享几何总时间，秒 | 18.966058 | 23.266575 |
| Neumann BVP 总时间，秒 | 59.345429 | 18.375215 |
| Dirichlet BVP 总时间，秒 | 80.238066 | 33.789564 |
| 整层进程时间，秒 | 158.942004 | 76.290157 |

本次记录中几何求交累计时间下降约 2.86 倍，但整层总时间反而是 on 更长。两次运行的非几何阶段也明显波动，不能据此宣称“整线版本整体快了若干倍”，也不能把总时间反向差异当成算法工作量变大。可确定的是几何查询、细分和 Newton 工作量下降、数值输出保持一致；稳定的端到端加速比需要在受控负载下重复测量，本轮未做这种性能统计。

另有较早的 [N32 逐边几何记录](https://github.com/yangdiwang/Symmetry-KFBI/blob/80495520e53ea14c16bacd88d6be1aa310111c09/tests/cases/trace_first_3d/results/all32_edges_20260909/N32/geometry.json)：3614 次直接查询、1244 个事件、0 未认证边；它支持 N32 查询数对照，但不作为本报告主力 N32/64 收敛阶的数据源。

### 5.3 原先 N64 为什么中止

修复前并不是已找到的 4928 个事件未认证，而是 4 条最终证实无交点的候选边仍被标成 `unresolved`，触发“所有候选边必须具有完整认证根集”的安全守卫。原始诊断保留在 [四条未认证边清单](https://github.com/yangdiwang/Symmetry-KFBI/blob/80495520e53ea14c16bacd88d6be1aa310111c09/tests/cases/trace_first_3d/results/python64_diagnostics_20260909/N64/uncertified_edges.txt) 和 [中止日志](https://github.com/yangdiwang/Symmetry-KFBI/blob/80495520e53ea14c16bacd88d6be1aa310111c09/tests/cases/trace_first_3d/results/python64_diagnostics_20260909/N64_stderr.log)。这些边的诊断 `near_tangent=false`，因此不能把这次失败简单归结为“已经确认的相切交点”。

原控制流在最近点迭代未收敛时直接退出，未继续尝试原本已有的独立分离证书。修复允许无 `box_root` 的盒子在最近点失败后仍尝试带接触容差和 roundoff 保护的正权有理 Bézier 控制凸包分离检查；只有整套检查成立才认证无根，否则仍保持 `unresolved`。它不借助端点标签猜测无根，不删除已找到的根，也未放宽容差或提高全局预算。

默认 `2h` 几何尺度、证书深度 6 下，四条边都已认证为空；各自 `closest_point_failures=1` 仍被保留，未篡改成最近点成功。邻近双根控制边仍保留 `t=0.2802921791890603` 和 `0.70691717680697819` 两个横截根。完整修复后 N64 的 on/off 运行也都通过几何准备。更详细的修复原理见 [实现说明第 5 节](TraceFirst_Implementation_20260909.md#5-whole-line-几何复用与安全回退)。

## 6. 资源复用与 Python 对照

### 6.1 固定算子缓存 A/B

[N32 Python 规则 A/B 记录](https://github.com/yangdiwang/Symmetry-KFBI/blob/80495520e53ea14c16bacd88d6be1aa310111c09/tests/cases/trace_first_3d/results/python32_cache_v2_20260909/summary.json) 中，Neumann 与 Dirichlet 均为 `cache_comparison_checked=true`，按访问构造和复用构造的固定算子最大差异 `cached_reference_max_error=0`。这是本地缓存等价性检查，不是“所有 C++ 与 Python 矩阵逐项相等”的证明。

主力最终运行没有再次执行 A/B：其 `cache_comparison_checked=false`，数值字段 0 只是默认值，不应当作该次重新验证的结果。A/B 在 N32 的额外耗时分别为 N `4.434006 s`、D `17.978583 s`，已包含于那次各 BVP 总时间。

| 默认方案的复用指标 | N/N32 | D/N32 | N/N64 | D/N64 |
|---|---:|---:|---:|---:|
| P3 中心构造数 | 2048 | 2048 | 8192 | 8192 |
| P2 中心数 / 从 P3 取得低阶数 | 2048 / 2048 | 2048 / 2048 | 8192 / 8192 | 8192 / 8192 |
| 行缓存命中 | 1080 | 1080 | 4202 | 4202 |
| P2 行评价 | 30904 | 71678 | 121642 | 280756 |
| P3 行评价 | 1408 | 1408 | 5654 | 5654 |
| 使用当前 q 的请求 | 18614 | 59018 | 72490 | 230138 |
| 邻近外迹锚点请求 | 88 | 9588 | 62 | 28030 |
| 远锚点 / Spread 事件回退 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

extended adapter 当前为 P2-only 中心也构造 cubic transfer，因此 P3 中心数包含这项工作，不能与 Python 存档中的“实际 Spread P3 中心数”直接比较。缓存保存仿射评价行，在 setup 结束后释放；不是每次 GMRES 重新求中心，也不是把缓存永久保留到所有网格层。

### 6.2 本地默认、Python 事件模式和包内结果

| 问题 / N | 默认 all 域内最大误差 | 本地 python 模式域内最大误差 | Python 包内最大误差 | 三者 GMRES |
|---|---:|---:|---:|---:|
| N / 32 | 1.147212530671515e-3 | 1.147212530671238e-3 | 1.147212530673514e-3 | 19 / 19 / 19 |
| N / 64 | 8.224600829453976e-5 | 8.224600829448425e-5 | 8.224600832867912e-5 | 18 / 18 / 18 |
| D / 32 | 1.681273765828939e-4 | 1.681273765830049e-4 | 1.681273765828939e-4 | 14 / 14 / 14 |
| D / 64 | 3.672979220814554e-5 | 3.672979220814554e-5 | 3.672979221069905e-5 | 13 / 13 / 13 |

默认 all 与本地 python 规则的域内最大误差数值之差最大为 `2.776e-16`；本地 python 与包内该指标之差最大为 `3.420e-14`。默认密度最大误差与包内同一 trace 采样指标之差最大约 `3.831e-14`。这里比较的是各项标量指标，不是已经计算出的逐网格场最大差异，不能把两者混为一谈。

all 模式保留同侧端点短边上的全部事件；Python 模式过滤这类端点并选靠目标端点事件。此次结果接近并不证明两种算法对任意薄壁、多次穿越或特征几何等价。两层都存在偶数交点边；默认 trace-first Restrict 仍没有全支撑路径认证。

Python 存档的密度独立验证误差没有在本地重新计算。可查存档，但不可将它与本地 trace Gauss 最大误差串联计算一个“跨采样集收敛阶”。

## 7. 耗时：保留原始壁钟，不作未经控制的速度结论

### 7.1 主力最终运行的分项时间

单位均为秒。`BVP 总时间` 不含共享几何，也不含最终结果文件写出；它包含当前 BVP 内部的准备、迭代、恢复和诊断。共享几何只按网格层计一次，不能在 N/D 两次相加时重复计算。

| 阶段 | N/N32 | D/N32 | N/N64 | D/N64 |
|---|---:|---:|---:|---:|
| 密度 / 精确嵌入 | 0.840395 | 0.542144 | 3.005094 | 0.609472 |
| 几何请求规划 | 0.225783 | 0.932248 | 1.148470 | 1.720902 |
| Spread 构造 | 0.878376 | 1.364156 | 13.090588 | 2.890091 |
| Restrict 构造 | 5.718539 | 11.934348 | 22.161659 | 41.505116 |
| 投影矩阵准备 | 0.119128 | 0.050061 | 1.565467 | 3.581252 |
| 仿射右端 | 0.290373 | 0.071638 | 1.240106 | 2.000135 |
| GMRES 调用 | 4.988373 | 1.597962 | 15.166250 | 21.639726 |
| BVP 总时间 | 13.879767 | 16.936452 | 59.345429 | 80.238066 |
| Poisson 累计，重叠项 | 5.528385 | 1.744763 | 17.167421 | 23.595498 |
| matvec 累计，重叠项 | 4.958287 | 1.593801 | 15.149090 | 21.626135 |

Poisson、matvec 和 GMRES 含相互重叠的工作，不可相加求总耗时。表内单列阶段也并非穷尽 BVP 总时间的每一段工作。

| 网格层 | 共享几何 | N BVP | D BVP | 完整进程壁钟 | 退出码 / 超时 |
|---|---:|---:|---:|---:|---|
| 32 | 2.892606 | 13.879767 | 16.936452 | 34.282450 | 0 / false |
| 64 | 18.966058 | 59.345429 | 80.238066 | 158.942004 | 0 / false |

在这次主记录中，Restrict 是最大的单列 BVP 阶段：D/N32 占 D 总时间约 70.47%，D/N64 约 51.73%；Neumann 分别约 41.20%、37.34%。N64 共享几何为 `18.966 s`，其中记录的求交累计为 `5.290 s`，故这次不能把大量总耗时全归入求交。仍需注意这些占比描述的是该次壁钟，不是稳定的 CPU 周期剖面。

### 7.2 不同实际运行的总时间

| 本地运行 | N | 共享几何 | N BVP | D BVP | 整层进程 |
|---|---:|---:|---:|---:|---:|
| 主力 all，整线 on | 32 | 2.892606 | 13.879767 | 16.936452 | 34.282450 |
| python 规则，整线 on，含缓存 A/B | 32 | 2.851966 | 12.971087 | 35.328598 | 52.881663 |
| 主力 all，整线 on | 64 | 18.966058 | 59.345429 | 80.238066 | 158.942004 |
| python 规则，整线 on，无 A/B | 64 | 8.497749 | 12.903491 | 37.029574 | 60.078831 |
| 主力 all，整线 off | 64 | 23.266575 | 18.375215 | 33.789564 | 76.290157 |

N64 的 on/off 结果在误差、DOF、GMRES 和大部分算子评价计数上相同，但非几何壁钟阶段明显不同；这足以说明本轮环境下时间波动不能忽略。没有采集系统负载证据，所以不把波动确定归因于某个外部进程、CPU 调频或某个库。

### 7.3 Python 历史耗时只作来源记录

| 包内问题 / N | setup，秒 | solve，秒 | 包内 total，秒 |
|---|---:|---:|---:|
| N / 32 | 8.597590 | 0.023003 | 8.726160 |
| N / 64 | 34.222738 | 0.347783 | 35.014913 |
| D / 32 | 14.062979 | 0.025203 | 14.271163 |
| D / 64 | 53.236915 | 0.559963 | 54.661010 |

四条 Python 历史记录均 `geometry_cache_hit=true`，使用持久磁盘几何缓存；本地是当前机器的冷几何准备、不同的 bulk 求解与计时边界。这些数不能直接用于计算“C++ 相对 Python 的整体加速比”，也不能拿 Python 的热几何耗时减去本地冷几何耗时称为优化收益。

## 8. 测试状态与仍待验证事项

已完成的最初八项测试中，六项通过 CTest：`extended_tubular_cauchy_3d_test`、`python_torus_density_layout_3d_test`、`trace_first_case_3d_test`、`restrict_resource_plan_3d_test`、`resource_restrict_assembly_3d_test`、`direct_coefficient_cubic_cauchy_3d_test`。另两项 `nurbs_grid_line_cache_3d_test`、`trace_first_resource_3d_test` 在 CTest 启动时出现 `0xc0000139`，但同一二进制在明确运行库环境下直接执行均通过；resource 测试以后台重定向输出方式也通过。

该 CTest 子进程启动问题尚未定位到具体缺失入口。已检查无可执行文件旁冲突 DLL，并核查相关工具链依赖导入；未删除或替换机器运行库。不能将上述状态写成“八项 CTest 全通过”。

最终源码重新链接后，以下 **11 个测试程序已全部直接运行通过**。逐项日志保存在 [validation_final_20260909](https://github.com/yangdiwang/Symmetry-KFBI/tree/80495520e53ea14c16bacd88d6be1aa310111c09/tests/cases/trace_first_3d/results/validation_final_20260909/)：

1. `extended_tubular_cauchy_3d_test`
2. `python_torus_density_layout_3d_test`
3. `trace_first_case_3d_test`
4. `nurbs_grid_line_cache_3d_test`
5. `trace_first_resource_3d_test`
6. `restrict_resource_plan_3d_test`
7. `resource_restrict_assembly_3d_test`
8. `direct_coefficient_cubic_cauchy_3d_test`
9. `nurbs_torus_empty_edge_replay_3d_test`
10. `nurbs_polar_intersection_3d_test`
11. `grid_edge_event_3d_test`

新增 replay 中的双根反向强断言也已验证，[原始日志](https://github.com/yangdiwang/Symmetry-KFBI/blob/80495520e53ea14c16bacd88d6be1aa310111c09/tests/cases/trace_first_3d/results/validation_final_20260909/nurbs_torus_empty_edge_replay_3d_test.log) 记录 `NEIGHBOR_PROBE complete=true roots=2 transverse=2 unresolved=0` 及 `NEIGHBOR_REVERSE_MATCH=true`。这更新的是直接测试结果，不表示此前 CTest 启动异常已经修复。

本轮没有完成、也不由现有结果隐含完成的事项：

- N=128 或更多网格层的渐近收敛验证。
- U/L 柱、空心圆柱或通用 C0 特征边、vertex 的新方案验证。
- 将当前双二次几何统一升为双三次 NURBS。
- 默认 trace-first Restrict 的 DDA/全路径分支认证及歧义自动精确回退。
- 将所有 extended tubular 投影都严格收敛到当前参数停止阈值。
- 本地独立密度采样、best approximation 或特征条带误差统计。
- 受控负载下重复运行、给出方差的性能基准。

因此当前可以作为基准保留的是：指定旋转圆环、指定密度与迹采样、N=32/64 的真实误差及迭代记录；独立证书修复解除 N64 空候选边阻断；资源复用与整线开关在已验证配置中未改变数值结果。不能将其扩大解释为所有几何、所有投影和所有网格密度均已通过。
