# 0. 总览

> 三个测例覆盖一层 MoE：Grouped GEMM（专家 FC1 / FC2，bench_hy4_grouped_gemm.py）、DeepEP dispatch / combine（专家并行通信，bench_hy4_ep.py）、vLLM 融合 MoE 层（vLLM 推理路径，dispatch / expert 后端可配置，bench_hy4_vllm_moe.py）。
>
> 代码仅供参考：可根据自己的软件栈和硬件实际情况改写调用方式（框架、设备、接口、启动方式都可以换），只需对齐以下四点，测得的 latency 即可横向比较：
> - 核心计算逻辑：各测例的「内部计算逻辑」一节（1.3、2.3、3.3），不允许任何额外的内部量化或降低累加精度；
> - 采样方式：输入数据、路由和每卡 token 数的生成方式（每卡 token 数见第 0.3 节，输入与路由采样见各测例的「输入构建」）；
> - 均衡度：路由的专家负载分布（默认均匀，可选 Zipf 热点），不得改成对自己有利的分布；
> - 精度：与参考实现比对的误差口径和阈值（各测例的通过条件）。
> 文档结构：本页为总览（配置、数据流、decode token 数口径）；第 1–3 篇分别是三个测例的说明，参考代码在 code/ 目录，仅供参考，口径以文档为准。

## 0. MoE 配置与本测试范围

### 0.1 配置

<table>
  <colgroup><col width="220"/><col width="200"/><col width="320"/></colgroup>
  <thead><tr><th>字段</th><th>值</th><th>对测试的含义</th></tr></thead>
  <tbody><tr><td>hidden_size</td><td>6144</td><td>dispatch / combine 每 token 的行宽；FC1 的 K、FC2 的 N</td></tr><tr><td>n_routed_experts</td><td>256</td><td>EP 大小 W 时每卡 256/W 个专家（EP8 为 32 个）</td></tr><tr><td>num_experts_per_tok</td><td>8</td><td>每 token 选 8 个专家；n_group = topk_group = 1，没有按节点限组路由</td></tr><tr><td>moe_intermediate_size</td><td>2048</td><td>FC1（gate_up）N = 4096，FC2（down）K = 2048</td></tr><tr><td>n_shared_experts</td><td>1</td><td>共享专家是普通 dense GEMM，不在本测试</td></tr><tr><td>量化</td><td>专家权重 MXFP4（UE8M0 scale），激活 FP8 e4m3 动态量化</td><td>对应 grouped GEMM 的 w4a8 模式；bf16 / fp8 模式便于没有 FP4 单元的硬件对比</td></tr></tbody>
</table>

### 0.2 一层 MoE 的数据流与测试边界

<table>
  <colgroup><col width="170"/><col width="380"/><col width="190"/></colgroup>
  <thead><tr><th>步骤</th><th>操作</th><th>位置</th></tr></thead>
  <tbody><tr><td>① Router</td><td>gate GEMV 6144→256，选 top-8，权重归一化</td><td>不在本测试</td></tr><tr><td>② Dispatch</td><td>把 token 发到持有其专家的卡；FP8 时同时传每 128 维一个的 scale</td><td>本文 bench_hy4_ep.py</td></tr><tr><td>③ FC1 grouped GEMM</td><td>每个本地专家 x[m_e, 6144] × W1[e]ᵀ → [m_e, 4096]</td><td>本文 bench_hy4_grouped_gemm.py</td></tr><tr><td>④ SwiGLU</td><td>[m_e, 4096] → [m_e, 2048]（逐元素，可与 FC1 融合）</td><td>不测</td></tr><tr><td>⑤ FC2 grouped GEMM</td><td>每个本地专家 h[m_e, 2048] × W2[e]ᵀ → [m_e, 6144]</td><td>本文 bench_hy4_grouped_gemm.py</td></tr><tr><td>⑥ Combine</td><td>把专家输出发回原卡并按 top-k 权重求和</td><td>本文 bench_hy4_ep.py</td></tr><tr><td>⑦ 共享专家与残差</td><td>dense MLP 6144→4096→6144，与 ⑥ 的结果相加</td><td>不在本测试</td></tr></tbody>
</table>

DeepEP 执行 ② ⑥，DeepGEMM grouped GEMM 执行 ③ ⑤。MegaMoE 把 ②③ 和 ⑤⑥ 各融合成一个 kernel，本测试按分开的算子测，融合方案的收益可以拿本测试四段之和作基线。

### 0.3 decode 场景的每卡 token 数（MTP）

decode 场景开 MTP（投机解码），每个用户每步要验证 1 + MTP 个 token，所以一次 MoE 前向的每卡 token 数 = 每卡并发用户数 × (MTP + 1)。MTP 取 5 / 6 / 7，每卡用户数从 1 扫到 128（1、2、4、8、12 … 128，4 以后步进 4，共 34 档；上限为单卡 128 个用户 decode），共 102 个用例，每卡 token 数 6–1024（去重后 87 个不同值）；三个测例的 decode 模式默认都跑这 102 个用例，用例名带后缀 U{用户数}xMTP{MTP}（如 T112-U16xMTP6）。

<table>
  <colgroup><col width="160"/><col width="160"/><col width="160"/><col width="160"/></colgroup>
  <thead><tr><th>每卡用户数</th><th>MTP = 5（×6）</th><th>MTP = 6（×7）</th><th>MTP = 7（×8）</th></tr></thead>
  <tbody><tr><td>1</td><td>6</td><td>7</td><td>8</td></tr><tr><td>2</td><td>12</td><td>14</td><td>16</td></tr><tr><td>4</td><td>24</td><td>28</td><td>32</td></tr><tr><td>8</td><td>48</td><td>56</td><td>64</td></tr><tr><td>12</td><td>72</td><td>84</td><td>96</td></tr><tr><td>16</td><td>96</td><td>112</td><td>128</td></tr><tr><td>20</td><td>120</td><td>140</td><td>160</td></tr><tr><td>24</td><td>144</td><td>168</td><td>192</td></tr><tr><td>28</td><td>168</td><td>196</td><td>224</td></tr><tr><td>32</td><td>192</td><td>224</td><td>256</td></tr><tr><td>36</td><td>216</td><td>252</td><td>288</td></tr><tr><td>40</td><td>240</td><td>280</td><td>320</td></tr><tr><td>44</td><td>264</td><td>308</td><td>352</td></tr><tr><td>48</td><td>288</td><td>336</td><td>384</td></tr><tr><td>52</td><td>312</td><td>364</td><td>416</td></tr><tr><td>56</td><td>336</td><td>392</td><td>448</td></tr><tr><td>60</td><td>360</td><td>420</td><td>480</td></tr><tr><td>64</td><td>384</td><td>448</td><td>512</td></tr><tr><td>68</td><td>408</td><td>476</td><td>544</td></tr><tr><td>72</td><td>432</td><td>504</td><td>576</td></tr><tr><td>76</td><td>456</td><td>532</td><td>608</td></tr><tr><td>80</td><td>480</td><td>560</td><td>640</td></tr><tr><td>84</td><td>504</td><td>588</td><td>672</td></tr><tr><td>88</td><td>528</td><td>616</td><td>704</td></tr><tr><td>92</td><td>552</td><td>644</td><td>736</td></tr><tr><td>96</td><td>576</td><td>672</td><td>768</td></tr><tr><td>100</td><td>600</td><td>700</td><td>800</td></tr><tr><td>104</td><td>624</td><td>728</td><td>832</td></tr><tr><td>108</td><td>648</td><td>756</td><td>864</td></tr><tr><td>112</td><td>672</td><td>784</td><td>896</td></tr><tr><td>116</td><td>696</td><td>812</td><td>928</td></tr><tr><td>120</td><td>720</td><td>840</td><td>960</td></tr><tr><td>124</td><td>744</td><td>868</td><td>992</td></tr><tr><td>128</td><td>768</td><td>896</td><td>1024</td></tr></tbody>
</table>

参数：--users 改用户数列表、--mtp 改 MTP 列表（如 --mtp 0 即不开 MTP）；--tokens 直接给每卡 token 数时忽略这两个参数。EP8 下每个专家平均分到的 token 数 = 每卡 token 数 × 8 卡 × top-8 ÷ 256 = 每卡 token 数 ÷ 4，即 1.5–256 行（1 个用户时多数专家只分到 0–2 行）。

### 0.4 profiler 补充列（ncu / msprof 更细粒度算子特征）

脚本默认输出的是延迟和它自己按有效 FLOPs / 字节算出的 TFLOPS、GB/s（见各测例的「输出列」）。为了解释不同硬件之间的差距、判断是算力受限还是访存/通信受限，结果里建议再补一组用 profiler 抓取的细粒度特征。做法：对单个用例（固定 case 与 token 档）用 NVIDIA ncu（或 Nsight Systems）、华为昇腾 msprof（或 MindStudio Insight）等工具单独 profile 一次，把下列特征作为对应用例的扩展列一并提交。这组列为选填但强烈建议，尤其是 achieved_TFLOPS、各利用率和 kernel 拆分。指标名随工具版本可能不同，按同义指标填即可。

<table>
  <colgroup><col width="150"/><col width="230"/><col width="220"/><col width="200"/></colgroup>
  <thead><tr><th>补充列</th><th>含义</th><th>NVIDIA ncu 指标</th><th>华为昇腾 msprof / MindStudio Insight 对应</th></tr></thead>
  <tbody><tr><td>kernels</td><td>完成该算子/阶段实际 launch 的 kernel 数（含量化、重排、GEMM、规约等）</td><td>nsys / ncu kernel 列表计数</td><td>msprof op_summary 中的 Task 计数</td></tr><tr><td>kernel_breakdown</td><td>各 kernel 名称及耗时占比（至少列出耗时前 3 的 kernel）</td><td>ncu --print-summary per-kernel Duration</td><td>msprof op_summary 各算子 Task Duration 占比</td></tr><tr><td>sm_throughput_pct</td><td>计算吞吐占峰值比例（Compute (SM) Throughput）</td><td>sm__throughput.avg.pct_of_peak_sustained_elapsed</td><td>AI Core 利用率（aicore_time / total_time）</td></tr><tr><td>mem_throughput_pct</td><td>访存吞吐占峰值比例（Memory Throughput）</td><td>gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed</td><td>MTE 搬运带宽利用率（aic_mte2_ratio 等）</td></tr><tr><td>dram_bw_pct / dram_GBs</td><td>DRAM 带宽利用率及实测带宽</td><td>dram__throughput.avg.pct_of_peak_sustained_elapsed / dram__bytes.sum</td><td>HBM 带宽利用率（msprof --sys-hardware-mem）</td></tr><tr><td>tensor_pct</td><td>Tensor Core / 矩阵单元利用率</td><td>sm__pipe_tensor_op_*.avg.pct_of_peak_sustained_active</td><td>Cube 单元利用率（aic_mac_ratio）</td></tr><tr><td>occupancy_pct</td><td>达成占用率（活跃 warp 占峰值比例）</td><td>sm__warps_active.avg.pct_of_peak_sustained_active</td><td>AI Core 占用（实际 block_dim / AI Core 总数）</td></tr><tr><td>l2_hit_pct</td><td>L2 / LLC 命中率</td><td>lts__t_sector_hit_rate.pct</td><td>L2 Cache 命中率（msprof --l2）</td></tr><tr><td>achieved_TFLOPS</td><td>profiler 口径实测算力（与脚本 TFLOPS 互校）</td><td>derived：FLOPs ÷ kernel Duration</td><td>同口径算力</td></tr><tr><td>stall_mem_pct</td><td>访存等待占比（判断是否带宽受限）</td><td>smsp__warp_issue_stalled_long_scoreboard 占比</td><td>MTE2 等待占比（aic_mte2_ratio）</td></tr><tr><td>sm_clock_MHz / power_W</td><td>实测 SM 频率与功耗（注明是否锁频）</td><td>nvidia-smi / DCGM（dmon）</td><td>npu-smi info（AI Core 频率、功耗）</td></tr><tr><td>regs / smem</td><td>每线程寄存器、每 block 共享内存（看占用瓶颈）</td><td>launch__registers_per_thread / launch__shared_mem_per_block</td><td>UB / L1 Buffer 用量</td></tr></tbody>
</table>

通信类测例（DeepEP）另补互联维度：NVLink / HCCS 带宽利用率、RDMA 带宽、通信 kernel 占用的 SM（或核）数；这些 ncu 的 nvlink__* 计数器或 nsys 的 NVLink 报表可取，msprof 打开 --sys-interconnection-profiling 看 HCCS / PCIe 互联统计。统一要求：profile 用的频率、SM/核预算与计时跑同一套，并在备注里写明互联拓扑（如 8 卡 NVLink / PCIe / 跨机 RDMA 网卡数）。此外，若能一并提供算子 profiling 的原始文件更好（如 ncu 的 .ncu-rep、Nsight Systems 的 .nsys-rep、msprof 的 PROF_* 原始目录或导出 CSV），便于复核上述补充列并自行取其他指标；可随结果一并提交，或在备注里给出文件链接，文件名建议带上对应的 case ID。
