"""MoE expert grouped-GEMM benchmark (one EP rank's local experts).

MoE config: hidden 6144, 256 routed experts, top-8, moe_intermediate 2048, 1 shared
expert (not tested here). With EP size `ep`, one rank owns E = 256/ep experts and
runs two grouped GEMMs per MoE layer, both NT (out = x @ w[e].T):
    fc1 (gate_up): x [m_e, 6144] x w1[e] [4096, 6144] -> [m_e, 4096]
    fc2 (down):    h [m_e, 2048] x w2[e] [6144, 2048] -> [m_e, 6144]
SwiGLU, top-k weighting and the shared expert are outside this kernel.

Per-expert row counts m_e come from a simulated top-8 router over T tokens on each
of `ep` ranks (CPU generator, so every implementation gets the same counts for one seed).
Two layouts, as in DeepGEMM:
  contiguous (prefill / training): x [M_pad, K], expert segments in ascending
      expert order, each starting at a multiple of 128 rows; padding rows have
      m_indices == -1 and their output is ignored.
  masked (decode, CUDA-graph friendly): x [E, max_m, K] with max_m = T * ep;
      only the first m_sizes[e] rows of expert e are valid.
FLOPs and bytes count valid rows only (padding is not credited).

Usage:
    python bench_hy4_grouped_gemm.py                        # contiguous, bf16, torch reference
    python bench_hy4_grouped_gemm.py --layout masked        # decode matrix
    python bench_hy4_grouped_gemm.py --dtype fp8 --impl my_mod:my_fn
    python bench_hy4_grouped_gemm.py --dtype w4a8 --impl my_mod:my_fn
    python bench_hy4_grouped_gemm.py --tokens 4096 --ops fc1 --ep 8 16 --csv out.csv

A kernel under test must have the same signature and output as `ref_grouped_gemm`:
    fn(x, x_scale, w, w_scale, layout) -> out   # BF16, [M_pad, N] or [E, max_m, N]

--dtype bf16 (default): x and w BF16, x_scale = w_scale = None.
--dtype fp8: x float8_e4m3fn with x_scale float32 [..., K/128] (1x128 per token);
    w float8_e4m3fn [E, N, K] with w_scale float32 [E, N/128, K/128] (128x128 block).
    All scales are powers of two (UE8M0 values stored as float32); value = fp8 * scale.
--dtype w4a8 (MXFP4 expert format): x as in fp8; w is MXFP4, uint8
    [E, N, K/2] holding two E2M1 codes per byte (low nibble = even k), w_scale uint8
    [E, N, K/32] E8M0 (scale = 2^(byte-127)) per 1x32 block.
The reference runs on the dequantized inputs, so the check measures the kernel itself.

Required internal logic (no extra quantization):
  out[r] = bf16( sum_k dequant(x)[r, k] * dequant(w[e])[n, k] ), accumulated in FP32,
  rounded to BF16 once. Inputs are used exactly as given: only lossless conversions
  (every element keeps its value, e.g. FP8/E2M1 -> BF16) are allowed; no requantizing
  to a lower precision or a coarser scale granularity, no FP16/TF32 rounding, no
  low-precision output. FP8 tensor-core partial sums must be promoted to FP32 at
  least every 128 K. Lossless weight re-layout may be cached inside fn and done
  outside the timed run; any transform of x / x_scale is timed.
"""

import argparse
import csv
import importlib
import statistics
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

HIDDEN = 6144
MOE_INTER = 2048
NUM_EXPERTS = 256
TOPK = 8
ALIGN = 128          # contiguous-layout segment alignment (rows)
FP8_MAX = 448.0
FP4_MAX = 6.0
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

OPS = {"fc1": (2 * MOE_INTER, HIDDEN),   # (N, K)
       "fc2": (HIDDEN, MOE_INTER)}
PREFILL_TOKENS = [1024, 4096, 8192, 16384]


@dataclass
class Layout:
    kind: str                       # "contiguous" or "masked"
    m_sizes: torch.Tensor           # int32 [E], valid rows per expert
    m_offsets: torch.Tensor = None  # int32 [E+1], contiguous: segment starts (multiples of 128)
    m_indices: torch.Tensor = None  # int32 [M_pad], contiguous: expert id per row, -1 = padding


def route_counts(tokens, ep, routing="uniform", seed=0):
    """Rows each of rank 0's E = 256/ep experts receives when every rank routes
    `tokens` tokens through a top-8 router (Gumbel top-k, no replacement)."""
    g = torch.Generator().manual_seed(seed)
    logp = torch.zeros(NUM_EXPERTS)
    if routing == "zipf":
        logp = -torch.log(torch.arange(1, NUM_EXPERTS + 1, dtype=torch.float32))
        logp = logp[torch.randperm(NUM_EXPERTS, generator=g)]
    counts = torch.zeros(NUM_EXPERTS, dtype=torch.int64)
    total = tokens * ep
    for s in range(0, total, 65536):
        n = min(65536, total - s)
        u = torch.rand(n, NUM_EXPERTS, generator=g).clamp_(1e-20, 1.0)
        idx = (logp - torch.log(-torch.log(u))).topk(TOPK, dim=1).indices
        counts += torch.bincount(idx.flatten(), minlength=NUM_EXPERTS)
    return counts[:NUM_EXPERTS // ep].to(torch.int32)


def make_layout(m_sizes, kind, max_m, device):
    if kind == "masked":
        return Layout(kind, m_sizes.to(device))
    padded = (m_sizes + ALIGN - 1) // ALIGN * ALIGN
    offsets = torch.zeros(len(m_sizes) + 1, dtype=torch.int32)
    offsets[1:] = torch.cumsum(padded, 0)
    m_indices = torch.full((int(offsets[-1]),), -1, dtype=torch.int32)
    for e, m in enumerate(m_sizes.tolist()):
        m_indices[offsets[e]:offsets[e] + m] = e
    return Layout(kind, m_sizes.to(device), offsets.to(device), m_indices.to(device))


def valid_mask(layout, rows_shape):
    """Bool mask over the leading dims of x marking valid rows."""
    if layout.kind == "contiguous":
        return layout.m_indices >= 0
    e, max_m = rows_shape
    return torch.arange(max_m, device=layout.m_sizes.device)[None, :] < layout.m_sizes[:, None]


def pow2_scale(amax, qmax):
    return torch.exp2(torch.ceil(torch.log2(amax.clamp_min(1e-30) / qmax)))


def quant_fp8_rows(x):
    """[..., K] -> (float8_e4m3fn [..., K], float32 scale [..., K/128])."""
    xb = x.float().unflatten(-1, (-1, 128))
    scale = pow2_scale(xb.abs().amax(-1), FP8_MAX)
    q = (xb / scale.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.flatten(-2), scale


def quant_fp8_blocks(w):
    """[E, N, K] -> (float8_e4m3fn [E, N, K], float32 scale [E, N/128, K/128])."""
    E, N, K = w.shape
    wb = w.float().reshape(E, N // 128, 128, K // 128, 128)
    scale = pow2_scale(wb.abs().amax(dim=(2, 4)), FP8_MAX)
    q = (wb / scale[:, :, None, :, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.reshape(E, N, K), scale


def quant_mxfp4(w):
    """[E, N, K] -> (uint8 [E, N, K/2] packed E2M1, uint8 [E, N, K/32] E8M0)."""
    mids = torch.tensor([(a + b) / 2 for a, b in zip(E2M1, E2M1[1:])], device=w.device)
    packed, scales = [], []
    for we in w:                                    # one expert at a time to bound memory
        wb = we.float().unflatten(-1, (-1, 32))
        scale = pow2_scale(wb.abs().amax(-1), FP4_MAX)
        v = wb / scale.unsqueeze(-1)
        code = torch.bucketize(v.abs(), mids).to(torch.uint8) | ((v < 0).to(torch.uint8) << 3)
        code = code.flatten(-2)
        packed.append(code[..., 0::2] | (code[..., 1::2] << 4))
        scales.append((torch.log2(scale) + 127).round().to(torch.uint8))
    return torch.stack(packed), torch.stack(scales)


def dequant_x(x, x_scale):
    if x_scale is None:
        return x.float()
    return (x.float().unflatten(-1, (-1, 128)) * x_scale.unsqueeze(-1)).flatten(-2)


def dequant_w(w, w_scale, e):
    """Expert e's weight as float32 [N, K]."""
    if w_scale is None:
        return w[e].float()
    if w.dtype == torch.float8_e4m3fn:
        s = w_scale[e].repeat_interleave(128, 0).repeat_interleave(128, 1)
        return w[e].float() * s
    lut = torch.tensor(E2M1 + [-v for v in E2M1], device=w.device)
    p = w[e]
    code = torch.stack([p & 0xF, p >> 4], dim=-1).flatten(-2).long()
    s = torch.exp2(w_scale[e].float() - 127).repeat_interleave(32, -1)
    return lut[code] * s


def _expert_rows(layout, e):
    """Index (contiguous: row slice; masked: (e, slice)) of expert e's valid rows."""
    m = int(layout.m_sizes[e])
    if layout.kind == "contiguous":
        s = int(layout.m_offsets[e])
        return slice(s, s + m)
    return (e, slice(0, m))


def ref_grouped_gemm(x, x_scale, w, w_scale, layout):
    """Per-expert loop; BF16 matmul on dequantized inputs."""
    E, N = w.shape[0], w.shape[1]
    out = torch.zeros(*x.shape[:-1], N, dtype=torch.bfloat16, device=x.device)
    for e in range(E):
        if int(layout.m_sizes[e]) == 0:
            continue
        r = _expert_rows(layout, e)
        xe = dequant_x(x[r], None if x_scale is None else x_scale[r]).to(torch.bfloat16)
        out[r] = xe @ dequant_w(w, w_scale, e).to(torch.bfloat16).t()
    return out


def check(out, x, x_scale, w, w_scale, layout, rows_per_expert):
    """Cosine and relative L2 vs an fp32 golden on the first rows of every expert."""
    got, ref = [], []
    for e in range(w.shape[0]):
        m = min(int(layout.m_sizes[e]), rows_per_expert)
        if m == 0:
            continue
        r = _expert_rows(layout, e)
        r = slice(r.start, r.start + m) if layout.kind == "contiguous" else (e, slice(0, m))
        xe = dequant_x(x[r], None if x_scale is None else x_scale[r])
        ref.append((xe @ dequant_w(w, w_scale, e).t()).flatten())
        got.append(out[r].float().flatten())
    a, b = torch.cat(got), torch.cat(ref)
    cos = F.cosine_similarity(a, b, dim=0).item()
    rel = ((a - b).norm() / b.norm()).item()
    return cos, rel


def make_inputs(op, layout, ep, tokens, dtype, device, seed=0):
    N, K = OPS[op]
    E = NUM_EXPERTS // ep
    g = torch.Generator(device=device).manual_seed(seed)
    rows = (layout.m_indices.numel(),) if layout.kind == "contiguous" else (E, tokens * ep)
    x = torch.randn(*rows, K, generator=g, device=device, dtype=torch.bfloat16)
    x = x * valid_mask(layout, rows).unsqueeze(-1)          # padding rows are zero
    w = torch.randn(E, N, K, generator=g, device=device, dtype=torch.bfloat16) / K ** 0.5
    if dtype == "bf16":
        return x, None, w, None
    xq, xs = quant_fp8_rows(x)
    wq, ws = quant_fp8_blocks(w) if dtype == "fp8" else quant_mxfp4(w)
    return xq, xs, wq, ws


def traffic_bytes(op, m_sizes, dtype):
    """Compulsory bytes: valid x rows (+scales), weights of experts with m > 0
    (+scales), BF16 output rows."""
    N, K = OPS[op]
    rows = int(m_sizes.sum())
    active = int((m_sizes > 0).sum())
    bx, bw = {"bf16": (2, 2), "fp8": (1, 1), "w4a8": (1, 0.5)}[dtype]
    xs = 0 if dtype == "bf16" else rows * (K // 128) * 4
    ws = {"bf16": 0, "fp8": (N // 128) * (K // 128) * 4, "w4a8": N * (K // 32)}[dtype]
    return rows * K * bx + xs + active * (N * K * bw + ws) + rows * N * 2


def _sync(device):
    kind = torch.device(device).type
    if kind != "cpu":
        getattr(torch, kind).synchronize()


def time_kernel(fn, args, device, warmup, iters, flush_mb=256):
    """Median device time in µs of `fn(*args)`, flushing L2 before every run."""
    kind = torch.device(device).type
    flush = torch.empty(flush_mb * 1024 * 1024, dtype=torch.uint8, device=device)
    for _ in range(warmup):
        fn(*args)
    _sync(device)
    times = []
    for _ in range(iters):
        flush.zero_()
        if kind == "cpu":
            t0 = time.perf_counter()
            fn(*args)
            times.append((time.perf_counter() - t0) * 1e6)
            continue
        ev = getattr(torch, kind).Event
        start, end = ev(enable_timing=True), ev(enable_timing=True)
        start.record()
        fn(*args)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    return statistics.median(times)


def load_impl(spec):
    if spec == "ref":
        return ref_grouped_gemm
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


DECODE_USERS = [1, 2] + list(range(4, 129, 4))
DECODE_MTP = [5, 6, 7]


def token_cases(tokens, users, mtp, decode, prefill_default):
    """[(tokens per rank, case suffix)]. Decode runs users x (mtp + 1) tokens per rank."""
    if tokens:
        return [(t, "") for t in tokens]
    if decode or users or mtp:
        return [(u * (m + 1), f"-U{u}xMTP{m}") for u in users or DECODE_USERS for m in mtp or DECODE_MTP]
    return [(t, "") for t in prefill_default]


def tag(n):
    return f"{n // 1024}K" if n >= 1024 and n % 1024 == 0 else str(n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--impl", default="ref", help="'ref' or module:function of the kernel under test")
    ap.add_argument("--layout", choices=["contiguous", "masked"], default="contiguous",
                    help="contiguous: prefill/training; masked: decode")
    ap.add_argument("--dtype", choices=["bf16", "fp8", "w4a8"], default="bf16")
    ap.add_argument("--ops", nargs="+", choices=list(OPS), default=list(OPS))
    ap.add_argument("--ep", type=int, nargs="+", default=[8], help="EP sizes (256 experts / ep per rank)")
    ap.add_argument("--tokens", type=int, nargs="+",
                    help="tokens per rank (default: 1K..16K contiguous; masked uses --users x (--mtp + 1))")
    ap.add_argument("--users", type=int, nargs="+",
                    help="decode: concurrent users per rank (default 1 2 4 8 ... 128)")
    ap.add_argument("--mtp", type=int, nargs="+",
                    help="decode: MTP draft tokens (default 5 6 7); tokens per rank = users x (mtp + 1)")
    ap.add_argument("--routing", choices=["uniform", "zipf"], default="uniform",
                    help="uniform: balanced router; zipf: hot experts, router weight ~ 1/r for a random popularity rank r = 1..256")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--check-rows", type=int, default=128,
                    help="rows per expert checked against the fp32 golden (0 = skip)")
    ap.add_argument("--min-cos", type=float, default=0.9999)
    ap.add_argument("--max-rel-err", type=float, default=0.005,
                    help="only BF16 output rounding is expected; extra quantization fails")
    ap.add_argument("--csv", help="write results to this CSV file")
    args = ap.parse_args()
    cases = token_cases(args.tokens, args.users, args.mtp, args.layout == "masked", PREFILL_TOKENS)

    fn = load_impl(args.impl)
    header = ["case", "op", "ep", "experts", "tokens", "rows", "m_min", "m_max", "N", "K",
              "latency_us", "TFLOPS", "GB/s", "cos_vs_ref", "rel_err", "pass"]
    print(",".join(header))
    results = []
    lay = "C" if args.layout == "contiguous" else "M"
    for ep in args.ep:
        assert NUM_EXPERTS % ep == 0, "ep must divide 256"
        for tokens, suffix in cases:
            m_sizes = route_counts(tokens, ep, args.routing, args.seed)
            layout = make_layout(m_sizes, args.layout, tokens * ep, args.device)
            for op in args.ops:
                N, K = OPS[op]
                case = f"GG-{lay}-{op.upper()}-{args.dtype}-EP{ep}-T{tag(tokens)}{suffix}"
                x, xs, w, ws = make_inputs(op, layout, ep, tokens, args.dtype, args.device, args.seed)
                call = (x, xs, w, ws, layout)

                cos, rel, ok = float("nan"), float("nan"), "unchecked"
                if args.check_rows:
                    out = fn(*call)
                    cos, rel = check(out, x, xs, w, ws, layout, args.check_rows)
                    ok = "yes" if cos >= args.min_cos and rel <= args.max_rel_err else "NO"
                    del out

                lat = time_kernel(fn, call, args.device, args.warmup, args.iters)
                rows = int(m_sizes.sum())
                flops = 2 * rows * N * K
                row = [case, op, ep, NUM_EXPERTS // ep, tokens, rows, int(m_sizes.min()), int(m_sizes.max()),
                       N, K, f"{lat:.2f}", f"{flops / lat / 1e6:.2f}",
                       f"{traffic_bytes(op, m_sizes, args.dtype) / lat / 1e3:.1f}",
                       f"{cos:.5f}", f"{rel:.4f}", ok]
                print(",".join(map(str, row)), flush=True)
                results.append(row)
                del x, xs, w, ws, call

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(header)
            wr.writerows(results)


if __name__ == "__main__":
    main()
