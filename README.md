# Hy4bench

MoE 层测试规范与测试脚本：Grouped GEMM（GMM）、DeepEP dispatch / combine、vLLM 融合 MoE 层。
配置为 hidden 6144、256 个路由专家、top-8、moe_intermediate 2048，专家权重 MXFP4、激活 FP8 动态量化。

## 目录

- [0. 总览](docs/0-overview.md)
  - [0. MoE 配置与本测试范围](docs/0-overview.md#0-moe-配置与本测试范围)
    - [0.1 配置](docs/0-overview.md#01-配置)
    - [0.2 一层 MoE 的数据流与测试边界](docs/0-overview.md#02-一层-moe-的数据流与测试边界)
    - [0.3 decode 场景的每卡 token 数（MTP）](docs/0-overview.md#03-decode-场景的每卡-token-数mtp)
    - [0.4 profiler 补充列（ncu / msprof 更细粒度算子特征）](docs/0-overview.md#04-profiler-补充列ncu--msprof-更细粒度算子特征)
- [1. Grouped GEMM（bench_hy4_grouped_gemm.py）](docs/1-grouped-gemm.md)
  - [1.1 运行环境与测试命令](docs/1-grouped-gemm.md#11-运行环境与测试命令)
  - [1.2 算子签名与数据格式](docs/1-grouped-gemm.md#12-算子签名与数据格式)
  - [1.3 内部计算逻辑与禁止事项（不允许额外内部量化）](docs/1-grouped-gemm.md#13-内部计算逻辑与禁止事项不允许额外内部量化)
  - [1.4 输入构建、通过条件、计时与输出列](docs/1-grouped-gemm.md#14-输入构建通过条件计时与输出列)
- [2. DeepEP dispatch / combine（bench_hy4_ep.py）](docs/2-deepep.md)
  - [2.1 运行环境与测试命令](docs/2-deepep.md#21-运行环境与测试命令)
  - [2.2 接口签名与数据格式](docs/2-deepep.md#22-接口签名与数据格式)
  - [2.3 内部逻辑与禁止事项（不允许额外内部量化）](docs/2-deepep.md#23-内部逻辑与禁止事项不允许额外内部量化)
  - [2.4 输入构建、通过条件、计时与输出列](docs/2-deepep.md#24-输入构建通过条件计时与输出列)
  - [2.5 两种模式的差别](docs/2-deepep.md#25-两种模式的差别)
- [3. vLLM 融合 MoE 层（bench_hy4_vllm_moe.py）](docs/3-vllm-moe.md)
  - [3.1 定位与运行环境](docs/3-vllm-moe.md#31-定位与运行环境)
  - [3.2 组合与实现类](docs/3-vllm-moe.md#32-组合与实现类)
  - [3.3 内部逻辑与量化约束](docs/3-vllm-moe.md#33-内部逻辑与量化约束)
  - [3.4 通过条件、计时与输出列](docs/3-vllm-moe.md#34-通过条件计时与输出列)

## 脚本

| 脚本 | 测例 | 启动方式 |
|---|---|---|
| [bench_hy4_grouped_gemm.py](bench_hy4_grouped_gemm.py) | Grouped GEMM（专家 FC1 / FC2） | 单卡 `python` |
| [bench_hy4_ep.py](bench_hy4_ep.py) | DeepEP dispatch / combine | `torchrun`，EP 大小 = 进程数 |
| [bench_hy4_vllm_moe.py](bench_hy4_vllm_moe.py) | vLLM 融合 MoE 层 | `torchrun`，EP 大小 = 进程数 |

## 快速开始

```bash
# Grouped GEMM：contiguous（prefill）/ masked（decode）；--dtype bf16 | fp8 | w4a8
python bench_hy4_grouped_gemm.py --impl 模块名:函数名 --csv gg_c.csv
python bench_hy4_grouped_gemm.py --layout masked --impl 模块名:函数名 --csv gg_m.csv

# DeepEP：normal（prefill）/ ll（decode）；--dtype bf16 | fp8
torchrun --nproc_per_node 8 bench_hy4_ep.py --impl 模块名:工厂函数 --csv ep_n.csv
torchrun --nproc_per_node 8 bench_hy4_ep.py --mode ll --impl 模块名:工厂函数 --csv ep_ll.csv

# vLLM 融合 MoE：--pf deepep_ht | deepep_ll，--experts triton | cutlass | deep_gemm
torchrun --nproc_per_node 8 bench_hy4_vllm_moe.py --pf deepep_ll --experts deep_gemm --csv vm_ll.csv
```

不传 `--impl` 时跑脚本自带的参考实现。非 CUDA 设备：Grouped GEMM 与 DeepEP 脚本用 `--device` 指定（如 `npu`，需对应 torch 插件），DeepEP 脚本另用 `--backend` 指定通信后端（如 `hccl`）；vLLM 融合 MoE 测例走对应硬件的 vLLM 插件（如 vllm-ascend），用 `--experts-class` 接入。
