"""MoE layer through vLLM's fused-MoE modular kernel (serving path).

Builds vLLM's FusedMoEKernel = PrepareAndFinalize (dispatch / combine backend)
x Experts (grouped-GEMM backend) for the target MoE shapes and times one layer:
    prepare  = activation quant (if any) + dispatch
    experts  = FC1 grouped GEMM -> SwiGLU (+ FC2 input quant) -> FC2 grouped GEMM
    finalize = top-k weighted reduce + combine
MoE config: hidden 6144, 256 routed experts, top-8, moe_intermediate 2048. The shared
expert and the router are not part of the kernel. EP size = number of processes.

Usage (inside a vLLM image, one process per GPU):
    torchrun --nproc_per_node 8 bench_hy4_vllm_moe.py --pf deepep_ht --experts triton
    torchrun --nproc_per_node 8 bench_hy4_vllm_moe.py --pf deepep_ll --experts cutlass
    torchrun --nproc_per_node 8 bench_hy4_vllm_moe.py --pf deepep_ht --experts deep_gemm --tokens 4096

--pf picks vLLM's all2all backend: deepep_ht (= deepep_high_throughput), deepep_ll
(= deepep_low_latency), or any other vLLM all2all backend name. --experts picks the
experts class matching that backend's activation format (Standard for HT, Batched
for LL); --experts-class module:Class uses any other FusedMoEExpertsModular class,
e.g. one registered by an out-of-tree vLLM plugin (e.g. vllm-ascend):
    triton:    TritonExperts           / BatchedTritonExperts
    cutlass:   CutlassExpertsFp8       / CutlassBatchedExpertsFp8
    deep_gemm: DeepGemmExperts         / BatchedDeepGemmExperts
--quant: bf16 (no quantization), fp8_block (W 128x128, A 1x128 dynamic, DeepSeek
style), fp8_ptpc (W per output channel, A per token dynamic). Default per experts:
triton fp8_block, cutlass fp8_ptpc, deep_gemm fp8_block. Combinations vLLM itself
rejects (is_supported_config) are reported as "unsupported" and skipped.

No extra quantization: the BF16 input is built on the FP8 grid with every 1x128 block
and every token having amax = 448 * 2^-7, so any 1x128 / per-token FP8 quantizer
(FP32 or UE8M0 scales) reproduces it exactly. The only lossy step allowed is the W8A8
scheme's own dynamic quantization of the FC2 input, which the reference repeats
(--act-scale / --act-fused declare its scale format and whether SwiGLU is fused).
GEMM accumulation must be FP32-equivalent: Hopper FP8 "fast accumulation" over the
whole K (no promotion to FP32 at least every 128 K) alone gives ~0.065 relative error
on FC1 (K = 6144) and counts as extra precision loss. vLLM's per-channel FP8 kernels
(cutlass, and triton with fp8_ptpc) accumulate this way, so they land at 0.02-0.035.

Timing: each iteration flushes L2, barriers, holds the GPU ~5 ms so all ranks start
together, then records CUDA events around the three stages. Per iteration the stages
are taken from the critical-path rank (largest prepare + experts) and total from the
slowest rank; the table reports medians over iterations.
"""

import argparse
import csv
import os
import tempfile
from types import SimpleNamespace

import torch
import torch.nn.functional as F

HIDDEN = 6144
MOE_INTER = 2048
NUM_EXPERTS = 256
TOPK = 8
FP8_MAX = 448.0
X_SCALE = 2.0 ** -7

PF_BACKEND = {"deepep_ht": "deepep_high_throughput", "deepep_ll": "deepep_low_latency"}
EXPERTS = {
    ("deepep_ht", "triton"): ("triton_moe", "TritonExperts"),
    ("deepep_ht", "cutlass"): ("cutlass_moe", "CutlassExpertsFp8"),
    ("deepep_ht", "deep_gemm"): ("deep_gemm_moe", "DeepGemmExperts"),
    ("deepep_ll", "triton"): ("fused_batched_moe", "BatchedTritonExperts"),
    ("deepep_ll", "cutlass"): ("cutlass_moe", "CutlassBatchedExpertsFp8"),
    ("deepep_ll", "deep_gemm"): ("batched_deep_gemm_moe", "BatchedDeepGemmExperts"),
}
DEFAULT_QUANT = {"triton": "fp8_block", "cutlass": "fp8_ptpc", "deep_gemm": "fp8_block"}
PREFILL_TOKENS = [1024, 4096, 8192]


DECODE_USERS = [1, 2] + list(range(4, 129, 4))
DECODE_MTP = [5, 6, 7]


def token_cases(tokens, users, mtp, decode, prefill_default):
    """[(tokens per rank, case suffix)]. Decode runs users x (mtp + 1) tokens per rank."""
    if tokens:
        return [(t, "") for t in tokens]
    if decode or users or mtp:
        return [(u * (m + 1), f"-U{u}xMTP{m}") for u in users or DECODE_USERS for m in mtp or DECODE_MTP]
    return [(t, "") for t in prefill_default]


def pow2_scale(amax):
    return torch.exp2(torch.ceil(torch.log2(amax.clamp_min(1e-30) / FP8_MAX)))


def make_expert_weights(e, quant, device, seed):
    """Expert e's (w1 [2I, H], w1_scale, w2 [H, I], w2_scale), regenerated from a
    per-expert seed so any rank can rebuild any expert for the reference."""
    g = torch.Generator(device=device).manual_seed(seed * 1000003 + e)
    out = []
    for n, k in ((2 * MOE_INTER, HIDDEN), (HIDDEN, MOE_INTER)):
        w = torch.randn(n, k, generator=g, device=device, dtype=torch.float32) / k ** 0.5
        if quant == "bf16":
            out += [w.to(torch.bfloat16), None]
        elif quant == "fp8_block":
            wb = w.reshape(n // 128, 128, k // 128, 128)
            s = pow2_scale(wb.abs().amax(dim=(1, 3)))
            q = (wb / s[:, None, :, None]).to(torch.float8_e4m3fn).reshape(n, k)
            out += [q, s]
        else:                                                    # fp8_ptpc
            s = pow2_scale(w.abs().amax(dim=1, keepdim=True))
            out += [(w / s).to(torch.float8_e4m3fn), s]
    return out


def dequant_w(w, s, quant):
    if quant == "bf16":
        return w.float()
    if quant == "fp8_block":
        return w.float() * s.repeat_interleave(128, 0).repeat_interleave(128, 1)
    return w.float() * s


def make_hidden(tokens, device, seed):
    """BF16 input on the FP8 grid: every 128-block holds a +-448 element, scaled by 2^-7."""
    g = torch.Generator(device=device).manual_seed(seed)
    v = (torch.randn(tokens, HIDDEN, generator=g, device=device) * 64).clamp(-FP8_MAX, FP8_MAX)
    v = v.to(torch.float8_e4m3fn).float()
    v[:, ::128] = FP8_MAX * torch.sign(torch.randn(tokens, HIDDEN // 128, generator=g, device=device))
    return (v * X_SCALE).to(torch.bfloat16)


def make_routing(tokens, rank, routing, seed):
    g = torch.Generator().manual_seed(seed * 100003 + rank)
    logp = torch.zeros(NUM_EXPERTS)
    if routing == "zipf":
        logp = -torch.log(torch.arange(1, NUM_EXPERTS + 1, dtype=torch.float32))
        logp = logp[torch.randperm(NUM_EXPERTS, generator=torch.Generator().manual_seed(seed))]
    u = torch.rand(tokens, NUM_EXPERTS, generator=g).clamp_(1e-20, 1.0)
    topk_idx = (logp - torch.log(-torch.log(u))).topk(TOPK, dim=1).indices
    w = torch.rand(tokens, TOPK, generator=g) + 0.1
    return topk_idx, w / w.sum(1, keepdim=True)


def quant_act_ref(a, quant, ue8m0=False):
    """FC2 input quantization of the W8A8 scheme (dynamic, scale = amax/448, optionally
    rounded up to a power of two as DeepGEMM's UE8M0 path does)."""
    if quant == "bf16":
        return a
    ab = a.unflatten(-1, (-1, 128)) if quant == "fp8_block" else a.unsqueeze(-2)
    s = ab.abs().amax(-1, keepdim=True).clamp_min(1e-10) / FP8_MAX
    if ue8m0:
        s = torch.exp2(torch.ceil(torch.log2(s)))
    return ((ab / s).to(torch.float8_e4m3fn).float() * s).flatten(-2)


def reference(x, topk_idx, topk_w, quant, seed, act_ue8m0=False, act_bf16=True):
    """act_bf16: SwiGLU output rounded to BF16 before the FC2 input quantization
    (separate kernels); False for fused silu-mul-quant kernels."""
    out = torch.zeros(x.shape[0], HIDDEN, dtype=torch.float32, device=x.device)
    xf = x.float()
    for e in torch.unique(topk_idx).tolist():
        t, k = (topk_idx == e).nonzero(as_tuple=True)
        w1, s1, w2, s2 = make_expert_weights(e, quant, x.device, seed)
        h = (xf[t] @ dequant_w(w1, s1, quant).t()).to(torch.bfloat16).float()
        a = F.silu(h[:, :MOE_INTER]) * h[:, MOE_INTER:]
        if act_bf16 or quant == "bf16":
            a = a.to(torch.bfloat16).float()
        y = quant_act_ref(a, quant, act_ue8m0) @ dequant_w(w2, s2, quant).t()
        out.index_add_(0, t, y * topk_w[t, k][:, None])
    return out


class StageTimer:
    """Records CUDA events around the modular kernel's prepare / experts / finalize."""

    def __init__(self, impl):
        self.events, self.on = {}, False
        for name in ("_prepare", "_fused_experts", "_finalize"):
            setattr(impl, name, self._wrap(name, getattr(impl, name)))

    def _wrap(self, name, fn):
        def run(*a, **kw):
            if not self.on:
                return fn(*a, **kw)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            r = fn(*a, **kw)
            e1.record()
            self.events[name] = (e0, e1)
            return r
        return run

    def read(self):
        us = {k: a.elapsed_time(b) * 1e3 for k, (a, b) in self.events.items()}
        us["total"] = self.events["_prepare"][0].elapsed_time(self.events["_finalize"][1]) * 1e3
        return us


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pf", default="deepep_ht", help="deepep_ht, deepep_ll or a vLLM all2all backend name")
    ap.add_argument("--experts", choices=["triton", "cutlass", "deep_gemm"], default="triton")
    ap.add_argument("--experts-class", help="module:Class of a FusedMoEExpertsModular (overrides --experts)")
    ap.add_argument("--quant", choices=["bf16", "fp8_block", "fp8_ptpc"])
    ap.add_argument("--tokens", type=int, nargs="+",
                    help="tokens per rank (default: 1K/4K/8K for HT; LL uses --users x (--mtp + 1))")
    ap.add_argument("--users", type=int, nargs="+",
                    help="decode: concurrent users per rank (default 1 2 4 8 ... 128)")
    ap.add_argument("--mtp", type=int, nargs="+",
                    help="decode: MTP draft tokens (default 5 6 7); tokens per rank = users x (mtp + 1)")
    ap.add_argument("--routing", choices=["uniform", "zipf"], default="uniform")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--check-tokens", type=int, default=128, help="tokens per rank checked (0 = skip)")
    ap.add_argument("--act-scale", choices=["auto", "fp32", "ue8m0"], default="auto",
                    help="FC2 input scale format the reference assumes (auto: ask vLLM's DeepGEMM oracle)")
    ap.add_argument("--act-fused", choices=["auto", "yes", "no"], default="auto",
                    help="SwiGLU+quant fused (no BF16 rounding before quant); auto: yes for deep_gemm")
    ap.add_argument("--max-rel-err", type=float, help="default 0.01 bf16, 0.03 fp8")
    ap.add_argument("--csv", help="write results (rank 0) to this CSV file")
    args = ap.parse_args()
    args.quant = args.quant or DEFAULT_QUANT[args.experts]
    cases = token_cases(args.tokens, args.users, args.mtp, args.pf == "deepep_ll", PREFILL_TOKENS)
    max_tokens = 1 << (max(t for t, _ in cases) - 1).bit_length()
    # DeepEP LL asserts NVSHMEM_QP_DEPTH >= 2 * (max tokens per rank + 1); its default is 1024
    os.environ.setdefault("NVSHMEM_QP_DEPTH", str(max(1024, 4 * max_tokens)))
    if args.max_rel_err is None:
        args.max_rel_err = 0.01 if args.quant == "bf16" else 0.03
    os.environ["VLLM_USE_DEEP_GEMM"] = "1" if args.experts == "deep_gemm" else "0"

    import importlib
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (get_dp_group, get_pcp_group, get_tensor_model_parallel_world_size,
                                  init_distributed_environment, initialize_model_parallel)
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.all2all_utils import maybe_make_prepare_finalize
    from vllm.model_executor.layers.fused_moe.config import (FusedMoEConfig, FusedMoEParallelConfig,
                                                             FusedMoEQuantConfig, RoutingMethodType)
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8Dynamic128Sym, kFp8DynamicTokenSym, kFp8Static128BlockSym, kFp8StaticChannelSym)
    from vllm.v1.worker.workspace import init_workspace_manager

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.distributed.init_process_group(backend="cpu:gloo,cuda:nccl", device_id=device)
    assert NUM_EXPERTS % world == 0
    E = NUM_EXPERTS // world

    vllm_config = VllmConfig()
    vllm_config.model_config = SimpleNamespace(enforce_eager=True, is_moe=True,
                                               sleep_mode_offload_cudagraph=False)
    pc = vllm_config.parallel_config
    pc.data_parallel_size, pc.enable_expert_parallel = world, True
    pc.all2all_backend = PF_BACKEND.get(args.pf, args.pf)
    pc.data_parallel_rank, pc.rank = rank, 0
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(world_size=1, rank=0, local_rank=local_rank, backend="nccl",
                                     distributed_init_method=f"file://{tempfile.mkstemp()[1]}")
        initialize_model_parallel(1, 1)
    init_workspace_manager(device)

    header = ["case", "pf", "experts", "quant", "ep", "tokens", "total_us", "dispatch_us",
              "experts_us", "combine_us", "experts_TFLOPS", "rel_err", "pass"]
    results = []
    if args.experts_class:
        module, _, cls_name = args.experts_class.partition(":")
        args.experts = cls_name
    else:
        module, cls_name = EXPERTS[(args.pf, args.experts)]
        module = f"vllm.model_executor.layers.fused_moe.experts.{module}"
    cls = getattr(importlib.import_module(module), cls_name)
    keys = {"bf16": (None, None), "fp8_block": (kFp8Static128BlockSym, kFp8Dynamic128Sym),
            "fp8_ptpc": (kFp8StaticChannelSym, kFp8DynamicTokenSym)}[args.quant]

    with set_current_vllm_config(vllm_config):
        moe_pc = FusedMoEParallelConfig.make(
            tp_size_=get_tensor_model_parallel_world_size(), pcp_size_=get_pcp_group().world_size,
            dp_size_=get_dp_group().world_size, sp_size_=1, vllm_parallel_config=pc)
        moe = FusedMoEConfig(
            num_experts=NUM_EXPERTS, experts_per_token=TOPK, hidden_dim=HIDDEN,
            intermediate_size=MOE_INTER, num_local_experts=E, num_logical_experts=NUM_EXPERTS,
            moe_parallel_config=moe_pc, in_dtype=torch.bfloat16, max_num_tokens=max_tokens,
            activation=MoEActivation.SILU, device=device, routing_method=RoutingMethodType.Renormalize)
        ok_cfg, reason = cls.is_supported_config(cls, moe, keys[0], keys[1], cls.activation_format())
        if not ok_cfg:
            if rank == 0:
                print(f"unsupported,{args.pf},{args.experts},{args.quant},{world}: {reason}", flush=True)
            torch.distributed.destroy_process_group()
            return

        # Local expert weights, stacked in vLLM layout: w1 [E, 2I, H], w2 [E, H, I].
        parts = [make_expert_weights(rank * E + i, args.quant, device, args.seed) for i in range(E)]
        w1, s1, w2, s2 = (None if p[0] is None else torch.stack(p) for p in zip(*parts))
        del parts
        quant_kw = {}
        if args.quant != "bf16":
            quant_kw = dict(block_shape=[128, 128] if args.quant == "fp8_block" else None,
                            per_act_token_quant=args.quant == "fp8_ptpc",
                            per_out_ch_quant=args.quant == "fp8_ptpc")
        quant_config = FusedMoEQuantConfig.make(
            None if args.quant == "bf16" else torch.float8_e4m3fn, w1_scale=s1, w2_scale=s2, **quant_kw)
        pf = maybe_make_prepare_finalize(moe=moe, quant_config=quant_config, allow_new_interface=True)
        kw = dict(moe_config=moe, quant_config=quant_config)
        if cls.activation_format() == mk.FusedMoEActivationFormat.BatchedExperts:
            kw.update(max_num_tokens=moe.max_num_tokens, num_dispatchers=pf.num_dispatchers())
        kernel = mk.FusedMoEKernel(prepare_finalize=pf, fused_experts=cls(**kw))
        timer = StageTimer(kernel.impl)
        expert_map = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32, device=device)
        expert_map[rank * E:(rank + 1) * E] = torch.arange(E, dtype=torch.int32, device=device)
        act_ue8m0 = args.act_scale == "ue8m0"
        if args.act_scale == "auto" and args.experts == "deep_gemm":
            from vllm.utils.deep_gemm import DeepGemmQuantScaleFMT
            DeepGemmQuantScaleFMT.init_oracle_cache()
            act_ue8m0 = DeepGemmQuantScaleFMT._oracle_cache != DeepGemmQuantScaleFMT.FLOAT32
        act_bf16 = {"yes": False, "no": True}.get(args.act_fused, args.experts != "deep_gemm")
        flush = torch.empty(256 << 20, dtype=torch.uint8, device=device)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); torch.cuda._sleep(10_000_000); e1.record(); torch.cuda.synchronize()
        sleep_cycles = int(10_000_000 * 5.0 / e0.elapsed_time(e1))      # ~5 ms
        ids_dtype = pf.topk_indices_dtype() or torch.int64

        for T, suffix in cases:
            x = make_hidden(T, device, args.seed * 100003 + rank)
            topk_idx, topk_w = make_routing(T, rank, args.routing, args.seed)
            topk_idx, topk_w = topk_idx.to(device), topk_w.to(device)
            call = dict(w1=w1, w2=w2, topk_weights=topk_w, topk_ids=topk_idx.to(ids_dtype),
                        activation=MoEActivation.SILU, global_num_experts=NUM_EXPERTS,
                        expert_map=expert_map, apply_router_weight_on_input=False)
            across = torch.tensor([T] * world, dtype=torch.int, device="cpu")

            def run():
                with set_forward_context(None, vllm_config, num_tokens=T, num_tokens_across_dp=across):
                    return kernel.apply(hidden_states=x.clone(), **call)

            rel, ok = float("nan"), -1
            if args.check_tokens:
                out = run()
                n = min(args.check_tokens, T)
                ref = reference(x[:n], topk_idx[:n], topk_w[:n], args.quant, args.seed,
                                act_ue8m0, act_bf16=act_bf16)
                rel = ((out[:n].float() - ref).norm() / ref.norm()).item()
                ok = int(rel <= args.max_rel_err)
            for _ in range(args.warmup):
                run()
            torch.cuda.synchronize()
            samples = []
            timer.on = True
            for _ in range(args.iters):
                flush.zero_()
                torch.distributed.barrier()
                # GPU-side hold so every rank has queued the layer before any rank starts it
                torch.cuda._sleep(sleep_cycles)
                run()
                torch.cuda.synchronize()
                us = timer.read()
                samples.append([us[k] for k in ("total", "_prepare", "_fused_experts", "_finalize")])
            timer.on = False
            local = torch.tensor(samples, dtype=torch.float64, device=device)
            allr = [torch.empty_like(local) for _ in range(world)]
            torch.distributed.all_gather(allr, local)
            allr = torch.stack(allr)                                     # [rank, iter, stage]
            # Stages from the critical-path rank (last to finish experts): its combine has no
            # wait for slower ranks; total = slowest rank.
            crit = (allr[..., 1] + allr[..., 2]).argmax(0)
            it = torch.arange(args.iters, device=device)
            per_iter = torch.stack([allr[..., 0].max(0).values, allr[crit, it, 1],
                                    allr[crit, it, 2], allr[crit, it, 3]], 1)
            med = per_iter.median(0).values
            chk = torch.tensor([rel, ok], dtype=torch.float64, device=device)
            mx, mn = chk.clone(), chk.clone()
            torch.distributed.all_reduce(mx, op=torch.distributed.ReduceOp.MAX)
            torch.distributed.all_reduce(mn, op=torch.distributed.ReduceOp.MIN)
            counts = torch.bincount(topk_idx.flatten(), minlength=NUM_EXPERTS).to(torch.float64)
            torch.distributed.all_reduce(counts)
            pairs = counts.view(world, E).sum(1).max().item()           # busiest rank
            flops = 2 * pairs * (HIDDEN * 2 * MOE_INTER + MOE_INTER * HIDDEN)
            state = "unchecked" if mn[1] < 0 else ("yes" if mn[1] > 0 else "NO")
            tag = f"{T // 1024}K" if T >= 1024 and T % 1024 == 0 else str(T)
            row = [f"VM-{args.pf}-{args.experts}-{args.quant}-EP{world}-T{tag}{suffix}", args.pf, args.experts,
                   args.quant, world, T] + [f"{v:.1f}" for v in med.tolist()] + \
                  [f"{flops / med[2].item() / 1e6:.1f}", f"{mx[0].item():.4f}", state]
            if rank == 0:
                if not results:
                    print(",".join(header))
                print(",".join(map(str, row)), flush=True)
            results.append(row)
            del x, topk_idx, topk_w, call

    if args.csv and rank == 0:
        with open(args.csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(header)
            wr.writerows(results)
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
