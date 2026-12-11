# 1. Grouped GEMM

> 参考代码：[code/bench_hy4_grouped_gemm.py](../code/bench_hy4_grouped_gemm.py)（仅供参考，口径以本文为准）

> 缩写说明：本文中的 GMM 即 Grouped GEMM（分组矩阵乘，Grouped MatMul），指 MoE 各本地专家按各自 token 数分组执行的 FC1 / FC2 GEMM。

## 1.1 运行环境与测试命令

环境：Python 3 + PyTorch，单卡运行；默认在 cuda 上跑，其他设备用 --device 指定（如 npu，需对应 torch 插件）。

<table>
  <colgroup><col width="110"/><col width="230"/><col width="250"/><col width="200"/></colgroup>
  <thead><tr><th>测试矩阵</th><th>配置</th><th>命令</th><th>备注</th></tr></thead>
  <tbody><tr><td>contiguous（prefill / 训练）</td><td>EP8（每卡 32 专家）<br>每卡 token 数：1024 / 4096 / 8192 / 16384<br>算子：FC1、FC2</td><td>python bench_hy4_grouped_gemm.py --impl 模块名:函数名 --csv gg_c.csv</td><td>每档 token 数 FC1 和 FC2 各测一遍，共 8 组</td></tr><tr><td>masked（decode）</td><td>EP8（每卡 32 专家）<br>每卡 token 数：6–1024（102 个用例）<br>算子：FC1、FC2</td><td>python bench_hy4_grouped_gemm.py --layout masked --impl 模块名:函数名 --csv gg_m.csv</td><td>102 个用例 = 每卡用户数 1、2、4、8 … 128（34 档）× (MTP+1)，MTP = 5 / 6 / 7，对应关系见 0.3；FC1 和 FC2 各测一遍，共 204 组</td></tr><tr><td>FP8 模式</td><td>激活 1×128、权重 128×128 block FP8</td><td>上面命令加 --dtype fp8</td><td>scale 为 FP32，2 的整数次幂</td></tr><tr><td>W4A8 模式</td><td>激活 FP8 1×128，权重 MXFP4（UE8M0 scale，每 32 个一组）</td><td>上面命令加 --dtype w4a8</td><td>MXFP4 权重格式</td></tr><tr><td>不均衡路由（可选）</td><td>Zipf：router 打分权重 ∝ 1/r，r = 1…256 为随机分配的专家热度名次</td><td>上面命令加 --routing zipf</td><td>最热专家约 79% 的 token 会选中（均匀时 3.1%）；EP8 下最忙的卡负载约为平均的 1.6 倍</td></tr></tbody>
</table>

EP 大小可用 --ep 8 16 32 扫描（每卡 32 / 16 / 8 个专家），默认只需提交 EP8。

## 1.2 算子签名与数据格式

接入方式：最省事的是把 kernel 包成与 ref_grouped_gemm 同签名同输出的函数，用 --impl 接入，直接复用脚本的采样、计时和精度检查；也可以按自己的框架改写调用，只要输入、计算逻辑和精度口径与本节一致。不传 --impl 时测的是 PyTorch 参考实现。

```python
fn(x, x_scale, w, w_scale, layout) -> out  # BF16；contiguous 为 [M_pad, N]，masked 为 [E, max_m, N]
```

两个算子都是 NT 形式，即 out = x @ w[e]ᵀ，w 按 [E, N, K] 存放、K 连续：

<table>
  <colgroup><col width="100"/><col width="210"/><col width="210"/><col width="220"/></colgroup>
  <thead><tr><th>算子</th><th>x</th><th>w</th><th>out</th></tr></thead>
  <tbody><tr><td>FC1</td><td>[行, 6144]</td><td>[E, 4096, 6144]</td><td>[行, 4096]</td></tr><tr><td>FC2</td><td>[行, 2048]</td><td>[E, 6144, 2048]</td><td>[行, 6144]</td></tr></tbody>
</table>

layout 是一个 dataclass，两种布局与 DeepGEMM 的 contiguous / masked 一致：

<table>
  <colgroup><col width="130"/><col width="610"/></colgroup>
  <thead><tr><th>布局</th><th>说明</th></tr></thead>
  <tbody><tr><td>contiguous</td><td>x 为 [M_pad, K]，按专家号升序分段，每段起点是 128 的倍数。layout.m_sizes [E] 是每个专家的有效行数，layout.m_offsets [E+1] 是各段起点，layout.m_indices [M_pad] 给出每行的专家号，填充行为 -1。填充行输出不检查，也不计入 FLOPs。</td></tr><tr><td>masked</td><td>x 为 [E, max_m, K]，max_m = 每卡 token 数 × EP（与 DeepEP low-latency 的接收缓冲一致）。只有专家 e 的前 layout.m_sizes[e] 行有效，其余行的输出不检查。</td></tr></tbody>
</table>

三种数据格式（输出都是 BF16）：

<table>
  <colgroup><col width="90"/><col width="320"/><col width="330"/></colgroup>
  <thead><tr><th>--dtype</th><th>x / x_scale</th><th>w / w_scale</th></tr></thead>
  <tbody><tr><td>bf16</td><td>BF16，x_scale = None</td><td>BF16，w_scale = None</td></tr><tr><td>fp8</td><td>float8_e4m3fn；x_scale 为 float32 [..., K/128]，每 token 每 128 维一个</td><td>float8_e4m3fn [E, N, K]；w_scale 为 float32 [E, N/128, K/128]，128×128 一个</td></tr><tr><td>w4a8</td><td>同 fp8</td><td>MXFP4：uint8 [E, N, K/2]，每字节两个 E2M1 码（低 4 位是偶数 k）；w_scale 为 uint8 [E, N, K/32]，E8M0 编码，scale = 2^(byte−127)，每 32 个元素一个</td></tr></tbody>
</table>

所有 scale 都是 2 的整数次幂（UE8M0 语义），反量化值 = 量化值 × scale。

## 1.3 内部计算逻辑与禁止事项（不允许额外内部量化）

被测 kernel 的计算结果必须等价于：out[r, n] = bf16( Σ_k dequant(x)[r, k] × dequant(w[e])[n, k] )，FP32 累加，最后只舍入一次到 BF16。

<table>
  <colgroup><col width="150"/><col width="590"/></colgroup>
  <thead><tr><th>项</th><th>规定</th></tr></thead>
  <tbody><tr><td>输入精度</td><td>输入按给定格式原样使用。只允许无损转换（转换后每个元素数值不变），例如 FP8 / E2M1 反量化成 BF16 或 FP32 再算。</td></tr><tr><td>禁止的量化</td><td>禁止把输入再量化到更低精度或更粗的 scale 粒度：bf16 模式不得内部转 FP8 / INT8 / FP4；fp8 模式不得把 1×128 / 128×128 的 scale 合并成 per-token / per-channel / per-tensor 再量化，不得转 INT8 或 FP4；w4a8 模式不得把激活降到 FP4 或 INT4。BF16 转 FP16 会改变数值范围，转 TF32 会截断尾数，同样禁止。</td></tr><tr><td>累加</td><td>FP32 或更高精度累加。FP8 tensor core 内部累加器精度不足 FP32 时，至少每 128 个 K 提升一次到 FP32（与 DeepGEMM 做法一致）。</td></tr><tr><td>输出</td><td>BF16，只舍入一次；不得输出 FP8 或在中间结果上做额外舍入。</td></tr><tr><td>融合</td><td>不得融合 SwiGLU、top-k 加权或下一层的量化，输出就是纯 GEMM 结果。</td></tr><tr><td>预处理</td><td>权重的无损重排（转置、分块、shuffle、scale 布局转换）可以在 fn 内按张量缓存，只做一次、不计时，需在备注里说明；对 x / x_scale 的任何变换都计入时间；不得缓存输出。</td></tr></tbody>
</table>

违规会被精度检查抓到：参考实现只有 BF16 输出舍入误差（相对 L2 约 0.002），而 bf16 激活偷转 FP8 约 0.027，fp8 权重改成 per-channel 重量化约 0.029，都会超过 0.005 的阈值。

## 1.4 输入构建、通过条件、计时与输出列

<table>
  <colgroup><col width="150"/><col width="590"/></colgroup>
  <thead><tr><th>项</th><th>说明</th></tr></thead>
  <tbody><tr><td>每个专家的行数</td><td>模拟 EP 组内每卡 T 个 token 经 top-8 路由（Gumbel top-k，无放回），统计 0 号卡上 256/EP 个专家各收到多少行。用 CPU 随机数生成，同一 seed 下各方拿到完全相同的 m_e。均匀路由时每卡共约 8T 行，每专家平均 8T×EP/256 行（EP8 为 T/4）。输出列 rows、m_min、m_max 记录实际分布。</td></tr><tr><td>数据</td><td>x ~ N(0,1)，填充行置 0；w ~ N(0,1)/sqrt(K)；fp8 / w4a8 由 BF16 张量量化得到。</td></tr><tr><td>通过条件<br>（pass 列）</td><td>每个专家取前 128 个有效行，与反量化输入上的 fp32 参考对比；三种格式统一要求余弦相似度 ≥ 0.9999 且相对 L2 误差 ≤ 0.005 才算通过（只容许 BF16 输出舍入，额外量化会超限）。</td></tr><tr><td>计时方法</td><td>预热 10 次，测 100 次取中位数，每次前刷 256 MB L2；用设备 Event 计时，不含 host 同步开销。</td></tr><tr><td>FLOPs 与字节</td><td>FLOPs = 2 × Σm_e × N × K，只算有效行。字节 = 有效行的 x（含 scale）+ 有效专家（m_e > 0）的权重（含 scale）+ 有效行的 BF16 输出。</td></tr><tr><td>输出列</td><td>输出列为 case（用例 ID，如 GG-C-FC1-fp8-EP8-T4K）、op、ep、experts、tokens、rows、m_min、m_max、N、K、latency_us、TFLOPS、GB/s、cos_vs_ref、rel_err、pass。汇总时以 latency_us 为准。脚本本身只输出延迟和实测 TFLOPS / GB·s；更细粒度的算子特征（计算 / 访存 / Tensor Core 利用率、L2 命中率、kernel 拆分等）可用 ncu / msprof 等 profiler 抓取后作为扩展列提交，具体列定义见 0.4。</td></tr></tbody>
</table>
