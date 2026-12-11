# 2. DeepEP dispatch / combine

> 参考代码：[code/bench_hy4_ep.py](../code/bench_hy4_ep.py)（仅供参考，口径以本文为准）

## 2.1 运行环境与测试命令

环境：Python 3 + PyTorch + torch.distributed，每卡一个进程（torchrun 启动）。EP 大小等于进程数，须整除 256。cuda 默认用 nccl 后端，其他设备用 --device / --backend 指定（如 npu + hccl）。

<table>
  <colgroup><col width="110"/><col width="230"/><col width="250"/><col width="200"/></colgroup>
  <thead><tr><th>测试矩阵</th><th>配置</th><th>命令</th><th>备注</th></tr></thead>
  <tbody><tr><td>normal（prefill / 训练）</td><td>EP8 单机<br>每卡 token 数：1024 / 2048 / 4096 / 8192</td><td>torchrun --nproc_per_node 8 bench_hy4_ep.py --impl 模块名:工厂函数 --csv ep_n.csv</td><td>dispatch 按 (token, 目标卡) 去重</td></tr><tr><td>low-latency（decode）</td><td>EP8 单机<br>每卡 token 数：6–1024（102 个用例）</td><td>torchrun --nproc_per_node 8 bench_hy4_ep.py --mode ll --impl 模块名:工厂函数 --csv ep_ll.csv</td><td>102 个用例 = 每卡用户数 1、2、4、8 … 128（34 档）× (MTP+1)，MTP = 5 / 6 / 7，对应关系见 0.3</td></tr><tr><td>FP8 dispatch</td><td>dispatch：FP8 + 每 128 维一个 FP32 scale；combine：BF16</td><td>上面命令加 --dtype fp8</td><td>默认 dispatch 也是 BF16</td></tr><tr><td>跨机（可选）</td><td>EP16 / EP32</td><td>torchrun --nnodes 2 --nproc_per_node 8 --rdzv-endpoint 主机:端口 bench_hy4_ep.py ...</td><td>默认只需提交 EP8</td></tr></tbody>
</table>

## 2.2 接口签名与数据格式

接入方式：最省事的是提供一个与 RefEP 同签名的工厂函数，用 --impl 接入，直接复用脚本的采样、计时和校验；也可以按自己的通信库改写调用，只要数据语义、路由采样和精度口径与本节一致。不传 --impl 时测的是基于 all_to_all_single 的参考实现。

```python
ep = make_ep(group, num_experts, hidden, mode, max_tokens_per_rank)
recv_x, recv_x_scale, recv_topk_idx, recv_topk_weights, recv_count, handle = ep.dispatch(x, x_scale, topk_idx, topk_weights)
out = ep.combine(y, handle)  # BF16 [T, 6144]
```

<table>
  <colgroup><col width="150"/><col width="590"/></colgroup>
  <thead><tr><th>参数 / 返回</th><th>说明</th></tr></thead>
  <tbody><tr><td>x, x_scale</td><td>bf16：x 为 BF16 [T, 6144]，x_scale = None。fp8：x 为 float8_e4m3fn [T, 6144]，x_scale 为 float32 [T, 48]（每 128 维一个，2 的整数次幂）。dispatch 必须原样送达 FP8 字节和 scale。</td></tr><tr><td>topk_idx, topk_weights</td><td>int64 [T, 8] 全局专家号；float32 [T, 8] 路由权重。0 号卡持有专家 0..E−1，依此类推，E = 256/EP。</td></tr><tr><td>normal 模式输出</td><td>一个 token 对每个目标卡只发一次（不管它在该卡上命中几个专家）。recv_x [R, 6144]（fp8 时另有 recv_x_scale [R, 48]），行序不限；recv_topk_idx int64 [R, 8] 为本卡的本地专家号，不在本卡的为 −1；recv_topk_weights float32 [R, 8] 为对应权重，−1 处为 0。</td></tr><tr><td>normal 模式 combine</td><td>y 为 BF16 [R, 6144]，与 recv_x 同序。返回每个源 token 在各目标卡上的行之和（不乘权重，top-k 加权由调用方在 combine 前做）。</td></tr><tr><td>ll 模式输出</td><td>一个 token 对每个选中的专家各发一份。recv_x [E, T_max×EP, 6144]（fp8 时另有 recv_x_scale [E, T_max×EP, 48]），T_max 为 max_tokens_per_rank（本次运行中最大的每卡 token 数），专家 e 的前 recv_count[e] 行有效、行序不限；recv_topk_idx、recv_topk_weights 返回 None。</td></tr><tr><td>ll 模式 combine</td><td>y 为 BF16 [E, T_max×EP, 6144]，返回 Σ_k topk_weights[t, k] × y[(t, 专家 k) 所在行]，权重用 dispatch 时传入的 topk_weights。</td></tr><tr><td>recv_count</td><td>int32 [E]，每个本地专家要处理的行数（两种模式都返回，直接用作 grouped GEMM 的 m_sizes）。</td></tr><tr><td>handle</td><td>由实现方自定义，必须支持对同一个 handle 重复调用 combine（计时会重复调用）。</td></tr></tbody>
</table>

## 2.3 内部逻辑与禁止事项（不允许额外内部量化）

<table>
  <colgroup><col width="150"/><col width="590"/></colgroup>
  <thead><tr><th>项</th><th>规定</th></tr></thead>
  <tbody><tr><td>dispatch</td><td>只搬数据，不改数值：bf16 模式全程以 BF16 传输，不得内部转 FP8（如 DeepEP low-latency 的 use_fp8 选项）；fp8 模式原样传输给定的 FP8 字节和 scale，不得重新量化或改 scale 粒度。</td></tr><tr><td>combine</td><td>y 以 BF16 传输，不得压缩成 FP8、LogFMT 或其他低精度格式（如 DeepEP 的 LogFMT combine 选项）；规约用 FP32 累加，最后只舍入一次到 BF16。多机分层规约时中间结果以 BF16 转发是允许的（与 DeepEP 跨机 combine 一致）。</td></tr><tr><td>边界</td><td>dispatch 内不得做激活量化（fp8 的量化由调用方完成后传入）；combine 内不得融合共享专家相加、残差或下一层的量化。normal 模式 combine 不乘 top-k 权重，ll 模式按 dispatch 时传入的 topk_weights 加权。</td></tr></tbody>
</table>

## 2.4 输入构建、通过条件、计时与输出列

<table>
  <colgroup><col width="150"/><col width="590"/></colgroup>
  <thead><tr><th>项</th><th>说明</th></tr></thead>
  <tbody><tr><td>输入构建</td><td>每卡 T 个 token，x ~ N(0,1)；top-8 路由由 CPU 随机数按 (seed, rank) 生成（Gumbel top-k 无放回），权重随机正数并归一化。--routing zipf 可构造热点专家。</td></tr><tr><td>通过条件<br>（pass 列）</td><td>dispatch：每个本地专家的 recv_count 必须精确等于期望值；收到的行按原始 bit 计算整数指纹，与期望的多重集合逐个比对（与行序无关），normal 模式还要核对 recv_topk_idx 和 recv_topk_weights。combine 做两项检查：① 逐 bit 检查：让每个 token 只有一份非零贡献（normal 模式只保留 top-k 第 0 个专家所在卡的行，ll 模式用第 0 位为 1、其余为 0 的权重另做一次 dispatch），结果必须与期望值逐 bit 相同，任何有损传输都会失败；② 完整规约：所有贡献都非零，相对 L2 误差 ≤ 0.005。y 由收到的行乘 2 的整数次幂 ×(1+2⁻⁷) 构造，在 BF16 下精确但不在 FP8 网格上，FP8 压缩无法蒙混。所有卡都通过才算 yes。</td></tr><tr><td>计时方法</td><td>dispatch、combine 分开计时。预热 10 次，测 50 次；每次前刷 256 MB L2 并全卡 barrier，用设备 Event 计时，每卡取中位数，最后取所有卡里最慢的。normal 模式允许 host 同步（与 DeepEP do_cpu_sync=True 一致），该时间计入。</td></tr><tr><td>字节口径</td><td>每 token 负载：bf16 为 12288 B，fp8 为 6144 B + 48 个 float32 scale，共 6336 B；combine 都按 bf16 计。normal 模式按每个 token 的不同目标卡数计（EP8 均匀路由平均 5.29 个），ll 模式按 8 份计。GB/s 含发给本卡的部分（与 DeepEP 默认一致），GB/s_remote 只算跨卡部分；两者都是各卡平均发送字节 ÷ 最慢卡耗时。</td></tr><tr><td>输出列</td><td>输出列为 case（用例 ID，如 EP8-N-disp-fp8-T4K、EP8-LL-comb-bf16-T128）、op、mode、ep、tokens、dtype、latency_us、GB/s、GB/s_remote、rel_err、pass。汇总时以 latency_us 为准，并在备注里写明互联拓扑（如 8 卡 NVLink / PCIe / 跨机 RDMA 网卡数）和通信 kernel 占用的 SM 或核数。脚本本身只输出延迟和实测 TFLOPS / GB·s；更细粒度的算子特征（计算 / 访存 / Tensor Core 利用率、L2 命中率、kernel 拆分等）可用 ncu / msprof 等 profiler 抓取后作为扩展列提交，具体列定义见 0.4。通信类补充列（NVLink / HCCS 带宽利用率、RDMA 带宽、通信 kernel 占 SM 数）同见 0.4。</td></tr></tbody>
</table>

## 2.5 两种模式的差别

<table>
  <colgroup><col width="150"/><col width="295"/><col width="295"/></colgroup>
  <thead><tr><th>项</th><th>normal</th><th>low-latency（ll）</th></tr></thead>
  <tbody><tr><td>场景</td><td>prefill、训练</td><td>decode（需要能被 CUDA graph 捕获的场景）</td></tr><tr><td>发送粒度</td><td>每个 (token, 目标卡) 一份，卡内多个专家共享</td><td>每个 (token, 专家) 一份</td></tr><tr><td>接收布局</td><td>[R, 6144] 紧凑，R 运行时才知道</td><td>[E, T_max×EP, 6144] 固定大小缓冲，对应 grouped GEMM 的 masked 布局</td></tr><tr><td>瓶颈</td><td>带宽（GB/s 有意义）</td><td>延迟（看 latency_us）</td></tr></tbody>
</table>
