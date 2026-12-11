# 3. vLLM 融合 MoE 层

> 参考代码：[code/bench_hy4_vllm_moe.py](../code/bench_hy4_vllm_moe.py)（仅供参考，口径以本文为准）

## 3.1 定位与运行环境

前两个测例按纯算子测；本测例直接调用 vLLM 的融合 MoE 模块（FusedMoEKernel = PrepareAndFinalize × Experts），测的是 vLLM 推理实际走的路径：一层 MoE 被拆成 prepare（激活量化 + dispatch）、experts（FC1 → SwiGLU → FC2 输入量化 → FC2）、finalize（top-k 加权 + combine）三段，分别计时。dispatch / combine 后端和 expert 计算后端都用参数切换，组合是否合法由 vLLM 自己的 is_supported_config 判定。

环境：vLLM（需带 DeepEP 与 DeepGEMM 支持，如官方 vllm/vllm-openai 的 CUDA 版本），每卡一个进程用 torchrun 启动，EP 大小等于进程数。vLLM 内部接口变化快，测试需锁定 vLLM 版本。

<table>
  <colgroup><col width="150"/><col width="260"/><col width="330"/></colgroup>
  <thead><tr><th>参数</th><th>取值</th><th>备注</th></tr></thead>
  <tbody><tr><td>--pf</td><td>deepep_ht、deepep_ll，或 vLLM 其他 all2all 后端名（deepep_v2、mori、nixl_ep、allgather_reducescatter 等）</td><td>dispatch / combine 后端；deepep_ht 即 deepep_high_throughput（prefill），deepep_ll 即 deepep_low_latency（decode）</td></tr><tr><td>--experts</td><td>triton、cutlass、deep_gemm</td><td>expert 计算后端，按 --pf 的激活格式自动选标准版或 Batched 版类（见 3.2）</td></tr><tr><td>--experts-class</td><td>模块:类名</td><td>vLLM 插件（如 vllm-ascend）里的 experts 类，覆盖 --experts</td></tr><tr><td>--quant</td><td>bf16、fp8_block、fp8_ptpc</td><td>fp8_block：权重 128×128、激活 1×128 动态（DeepSeek 式）；fp8_ptpc：权重按输出通道、激活按 token 动态。默认 triton / deep_gemm 用 fp8_block，cutlass 用 fp8_ptpc（vLLM 的 cutlass FP8 MoE 不支持 128×128 分块）</td></tr><tr><td>每卡 token 数（HT）</td><td>1024 / 4096 / 8192</td><td>--tokens 可改</td></tr><tr><td>每卡 token 数（LL）</td><td>6–1024（102 个用例）</td><td>102 个用例 = 每卡用户数 1、2、4、8 … 128（34 档）× (MTP+1)，MTP = 5 / 6 / 7，对应关系见 0.3；--users、--mtp 或 --tokens 可改</td></tr><tr><td>--act-scale / --act-fused</td><td>fp32 或 ue8m0；yes 或 no</td><td>声明 FC2 输入量化的 scale 格式和 SwiGLU 是否与量化融合，参考实现按此复现；默认自动从 vLLM 读取（DeepGEMM 在 Hopper 上为 ue8m0 且融合）</td></tr></tbody>
</table>

命令示例：torchrun --nproc_per_node 8 bench_hy4_vllm_moe.py --pf deepep_ht --experts deep_gemm --csv out.csv

## 3.2 组合与实现类

<table>
  <colgroup><col width="110"/><col width="210"/><col width="210"/><col width="210"/></colgroup>
  <thead><tr><th>--experts</th><th>deepep_ht（Standard 格式）</th><th>deepep_ll（Batched 格式）</th><th>量化</th></tr></thead>
  <tbody><tr><td>triton</td><td>TritonExperts</td><td>BatchedTritonExperts</td><td>bf16 / fp8_block / fp8_ptpc</td></tr><tr><td>cutlass</td><td>CutlassExpertsFp8：vLLM 判定不支持（与 DeepEP HT 的 dispatch 布局不兼容）</td><td>CutlassBatchedExpertsFp8</td><td>fp8_ptpc</td></tr><tr><td>deep_gemm</td><td>DeepGemmExperts</td><td>BatchedDeepGemmExperts</td><td>fp8_block</td></tr></tbody>
</table>

## 3.3 内部逻辑与量化约束

<table>
  <colgroup><col width="150"/><col width="590"/></colgroup>
  <thead><tr><th>项</th><th>规定</th></tr></thead>
  <tbody><tr><td>唯一允许的量化</td><td>只允许量化方案本身规定的两处动态量化：MoE 输入（1×128 或按 token）和 FC2 输入（SwiGLU 输出，同粒度）。bf16 模式全程不量化。不得额外量化 dispatch / combine 的通信数据，不得改变量化粒度或权重格式。</td></tr><tr><td>输入无损</td><td>BF16 输入构造在 FP8 网格上，且每个 1×128 块、每个 token 的最大值都恰好是 448×2⁻⁷，所以无论用哪种 1×128 或按 token 的量化器（FP32 或 UE8M0 scale），MoE 输入量化都是精确的；DeepEP LL 在 dispatch 内做的 FP8 量化因此也不引入误差。</td></tr><tr><td>FC2 输入量化</td><td>scale = amax/448，FP32 或向上取整到 2 的幂（UE8M0）；参考实现按 --act-scale / --act-fused 复现同样的格式和舍入位置，需如实声明。</td></tr><tr><td>累加与输出</td><td>两个 GEMM 的累加精度必须等效 FP32：Hopper 上 FP8 tensor core 的内部累加器精度不足，必须至少每 128 个 K 提升到 FP32 一次（DeepGEMM / 1×128 分块方案天然如此），禁止整段 K 的 FP8 快速累加（cuBLAS use_fast_accum）。实测 FC1（K=6144）快速累加单此一项相对误差 0.065，关闭后 0.0006；vLLM 的 per-channel FP8 kernel（cutlass、triton + fp8_ptpc）属于快速累加，rel 落在 0.02–0.035，仅作性能参考，精度不合规。FC1 输出、SwiGLU 输出（非融合时）和最终输出为 BF16；combine 的 top-k 加权规约用 FP32 累加。</td></tr><tr><td>边界</td><td>不含 router、共享专家和残差；权重格式转换（如 scale 布局）在计时外完成。</td></tr></tbody>
</table>

## 3.4 通过条件、计时与输出列

<table>
  <colgroup><col width="150"/><col width="590"/></colgroup>
  <thead><tr><th>项</th><th>说明</th></tr></thead>
  <tbody><tr><td>输入构建</td><td>路由与前两个测例相同（每卡按 (seed, rank) 生成 top-8，CPU 随机数）；专家权重按专家号固定种子生成，fp8 的权重 scale 为 2 的整数次幂。</td></tr><tr><td>通过条件<br>（pass 列）</td><td>每卡取前 128 个 token，与 torch 参考实现（反量化权重、FP32 GEMM、按 3.3 复现中间量化）比对整层输出；相对 L2 误差 bf16 ≤ 0.01、fp8 ≤ 0.03。FC2 输入量化的舍入翻转会带来 0.01–0.02 的固有差异；scale 格式不一致（如 UE8M0 当成 FP32）约 0.035，会判 NO。</td></tr><tr><td>计时方法</td><td>预热 5 次，测 20 次；每次前刷 256 MB L2 并全卡 barrier，用 CUDA Event 分别记录三段和整层，每卡取中位数，最后取所有卡里最慢的。</td></tr><tr><td>输出列</td><td>case（如 VM-deepep_ht-deep_gemm-fp8_block-EP8-T4K）、pf、experts、quant、ep、tokens、total_us、dispatch_us（prepare）、experts_us、combine_us（finalize）、experts_TFLOPS（最忙卡的有效 FLOPs ÷ experts 段耗时）、rel_err、pass。汇总时以 total_us 及三段耗时为准。脚本本身只输出延迟和实测 TFLOPS / GB·s；更细粒度的算子特征（计算 / 访存 / Tensor Core 利用率、L2 命中率、kernel 拆分等）可用 ncu / msprof 等 profiler 抓取后作为扩展列提交，具体列定义见 0.4。分段 profile 时可对 prepare / experts / finalize 各取一组特征。</td></tr></tbody>
</table>
