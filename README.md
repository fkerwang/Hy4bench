# kernelBench-hy4

MoE 层测试规范：Grouped GEMM（GMM）、DeepEP dispatch / combine、vLLM 融合 MoE 层。
配置为 hidden 6144、256 个路由专家、top-8、moe_intermediate 2048，专家权重 MXFP4、激活 FP8 动态量化。

## 目录

- [0. 总览](docs/0-overview.md)
  - [0. MoE 配置与本测试范围](docs/0-overview.md#0-moe-配置与本测试范围)
    - [0.1 配置](docs/0-overview.md#01-配置)
    - [0.2 一层 MoE 的数据流与测试边界](docs/0-overview.md#02-一层-moe-的数据流与测试边界)
    - [0.3 decode 场景的每卡 token 数（MTP）](docs/0-overview.md#03-decode-场景的每卡-token-数mtp)
    - [0.4 profiler 补充列（ncu / msprof 更细粒度算子特征）](docs/0-overview.md#04-profiler-补充列ncu--msprof-更细粒度算子特征)
- [1. Grouped GEMM](docs/1-grouped-gemm.md)
  - [1.1 运行环境与测试命令](docs/1-grouped-gemm.md#11-运行环境与测试命令)
  - [1.2 算子签名与数据格式](docs/1-grouped-gemm.md#12-算子签名与数据格式)
  - [1.3 内部计算逻辑与禁止事项（不允许额外内部量化）](docs/1-grouped-gemm.md#13-内部计算逻辑与禁止事项不允许额外内部量化)
  - [1.4 输入构建、通过条件、计时与输出列](docs/1-grouped-gemm.md#14-输入构建通过条件计时与输出列)
- [2. DeepEP dispatch / combine](docs/2-deepep.md)
  - [2.1 运行环境与测试命令](docs/2-deepep.md#21-运行环境与测试命令)
  - [2.2 接口签名与数据格式](docs/2-deepep.md#22-接口签名与数据格式)
  - [2.3 内部逻辑与禁止事项（不允许额外内部量化）](docs/2-deepep.md#23-内部逻辑与禁止事项不允许额外内部量化)
  - [2.4 输入构建、通过条件、计时与输出列](docs/2-deepep.md#24-输入构建通过条件计时与输出列)
  - [2.5 两种模式的差别](docs/2-deepep.md#25-两种模式的差别)
- [3. vLLM 融合 MoE 层](docs/3-vllm-moe.md)
  - [3.1 定位与运行环境](docs/3-vllm-moe.md#31-定位与运行环境)
  - [3.2 组合与实现类](docs/3-vllm-moe.md#32-组合与实现类)
  - [3.3 内部逻辑与量化约束](docs/3-vllm-moe.md#33-内部逻辑与量化约束)
  - [3.4 通过条件、计时与输出列](docs/3-vllm-moe.md#34-通过条件计时与输出列)

## 参考代码

[code/](code/) 下的脚本是各测例的参考实现，仅作备注参考；测试口径以上面的文档为准，可按自己的软件栈改写调用方式。
