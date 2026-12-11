# 参考代码

本目录脚本仅作参考，测试口径（核心计算逻辑、采样方式、均衡度、精度）以 [docs](../README.md) 为准。

| 脚本 | 对应文档 | 启动方式 |
|---|---|---|
| [bench_hy4_grouped_gemm.py](bench_hy4_grouped_gemm.py) | [1. Grouped GEMM](../docs/1-grouped-gemm.md) | 单卡 `python` |
| [bench_hy4_ep.py](bench_hy4_ep.py) | [2. DeepEP dispatch / combine](../docs/2-deepep.md) | `torchrun`，EP 大小 = 进程数 |
| [bench_hy4_vllm_moe.py](bench_hy4_vllm_moe.py) | [3. vLLM 融合 MoE 层](../docs/3-vllm-moe.md) | `torchrun`，EP 大小 = 进程数 |

## 常用命令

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
