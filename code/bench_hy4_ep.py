"""MoE expert-parallel dispatch / combine benchmark (DeepEP-style).

MoE config: hidden 6144, 256 routed experts, top-8. With EP size W (= world size) each
rank owns E = 256/W consecutive experts. Every rank routes T tokens; dispatch sends
each token to the ranks owning its experts, combine brings expert outputs back.
Two modes, matching DeepEP:
  normal (prefill / training): a token goes to each destination rank ONCE, however
      many of its 8 experts live there. Output order is free.
  ll (low-latency decode): a token is sent once per selected expert, into a fixed
      [E, T_max * W, H] buffer per rank (masked layout of the grouped GEMM).

Usage (one process per device):
    torchrun --nproc_per_node 8 bench_hy4_ep.py                    # normal, bf16, torch reference
    torchrun --nproc_per_node 8 bench_hy4_ep.py --mode ll
    torchrun --nproc_per_node 8 bench_hy4_ep.py --dtype fp8 --impl my_mod:make_ep
    torchrun --nnodes 2 --nproc_per_node 8 ... bench_hy4_ep.py      # EP16 across 2 nodes

A module under test provides a factory with the same signature as `RefEP`:
    make_ep(group, num_experts, hidden, mode, max_tokens_per_rank) -> ep
    ep.dispatch(x, x_scale, topk_idx, topk_weights)
        -> recv_x, recv_x_scale, recv_topk_idx, recv_topk_weights, recv_count, handle
    ep.combine(y, handle) -> out [T, H] BF16
  x: BF16 [T, H] (x_scale None), or with --dtype fp8 float8_e4m3fn [T, H] plus x_scale
     float32 [T, H/128] (1x128 per token, power-of-two values). Dispatch must deliver
     the fp8 bytes and scales unchanged.
  topk_idx int64 [T, 8] global expert ids; topk_weights float32 [T, 8].
  normal: recv_x [R, H] (+ recv_x_scale [R, H/128]), one row per (source token,
     destination rank); recv_topk_idx int64 [R, 8] holds local expert ids (0..E-1),
     -1 for experts on other ranks; recv_topk_weights float32 [R, 8] the matching
     weights (0 where idx is -1). combine(y [R, H] BF16) returns, for each source
     token, the plain sum of its rows over destination ranks (top-k weighting is
     applied by the caller before combine).
  ll: recv_x [E, T_max * W, H] (+ recv_x_scale [E, T_max * W, H/128]); the first
     recv_count[e] rows of expert e are valid, in any order; recv_topk_idx and
     recv_topk_weights are None. combine(y [E, T_max * W, H] BF16) returns
     sum_k topk_weights[t, k] * y[row of (t, expert k)].
  recv_count int32 [E]: rows each local expert must process (both modes).
  The handle must stay valid for repeated combine calls.

Required internal logic (no extra quantization):
  dispatch moves bytes only: BF16 payload travels as BF16, FP8 payload and scales
  travel unchanged (no internal FP8 cast in bf16 mode, no re-scaling in fp8 mode).
  combine transports y as BF16 (no FP8 / LogFMT / other compression), accumulates in
  FP32 and rounds to BF16 once. Checks: dispatch must match bit-exactly; combine must
  be bit-exact on a run where each token has a single nonzero contribution (catches
  lossy transport on any path) and within --max-rel-err on the full reduction.
"""

import argparse
import csv
import importlib
import os
import statistics

import torch
import torch.distributed as dist

HIDDEN = 6144
NUM_EXPERTS = 256
TOPK = 8
FP8_MAX = 448.0
PREFILL_TOKENS = [1024, 2048, 4096, 8192]


def quant_fp8_rows(x):
    xb = x.float().unflatten(-1, (-1, 128))
    scale = torch.exp2(torch.ceil(torch.log2(xb.abs().amax(-1).clamp_min(1e-30) / FP8_MAX)))
    q = (xb / scale.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.flatten(-2), scale


def dequant(x, x_scale):
    if x_scale is None:
        return x.float()
    return (x.float().unflatten(-1, (-1, 128)) * x_scale.unsqueeze(-1)).flatten(-2)


def make_routing(tokens, rank, routing, seed):
    """Top-8 of 256 per token (Gumbel top-k, CPU generator so it is device-independent)."""
    g = torch.Generator().manual_seed(seed * 100003 + rank)
    logp = torch.zeros(NUM_EXPERTS)
    if routing == "zipf":
        gz = torch.Generator().manual_seed(seed)
        logp = -torch.log(torch.arange(1, NUM_EXPERTS + 1, dtype=torch.float32))
        logp = logp[torch.randperm(NUM_EXPERTS, generator=gz)]
    u = torch.rand(tokens, NUM_EXPERTS, generator=g).clamp_(1e-20, 1.0)
    topk_idx = (logp - torch.log(-torch.log(u))).topk(TOPK, dim=1).indices
    w = torch.rand(tokens, TOPK, generator=g) + 0.1
    return topk_idx, w / w.sum(1, keepdim=True)


def _raw(t):
    return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t


class RefEP:
    """torch.distributed all_to_all_single reference (host sync for counts)."""

    def __init__(self, group, num_experts, hidden, mode, max_tokens_per_rank):
        self.group, self.mode, self.hidden = group, mode, hidden
        self.world = dist.get_world_size(group)
        self.E = num_experts // self.world
        self.max_m = max_tokens_per_rank * self.world

    def _a2a(self, send, send_counts, recv_counts):
        if send is None:
            return None
        out = _raw(send).new_empty((sum(recv_counts),) + tuple(send.shape[1:]))
        dist.all_to_all_single(out, _raw(send).contiguous(), recv_counts, send_counts, group=self.group)
        return out.view(send.dtype)

    def _counts(self, dest):
        send = torch.bincount(dest, minlength=self.world)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.group)
        return send.tolist(), recv.tolist()

    def dispatch(self, x, x_scale, topk_idx, topk_weights):
        T = x.shape[0]
        if self.mode == "normal":
            dest_rank = torch.where(topk_idx >= 0, topk_idx // self.E, self.world)
            hit = torch.zeros(T, self.world + 1, dtype=torch.bool, device=x.device)
            hit.scatter_(1, dest_rank, True)
            pairs = hit[:, :self.world].t().nonzero()               # (rank, token), sorted by rank
            dest, tok = pairs[:, 0], pairs[:, 1]
            sc, rc = self._counts(dest)
            local = topk_idx[tok] - dest[:, None] * self.E
            off = (local < 0) | (local >= self.E) | (topk_idx[tok] < 0)
            local = local.masked_fill(off, -1)
            wts = topk_weights[tok].masked_fill(off, 0.0)
            recv_x = self._a2a(x[tok], sc, rc)
            recv_s = self._a2a(None if x_scale is None else x_scale[tok], sc, rc)
            recv_idx = self._a2a(local, sc, rc)
            recv_w = self._a2a(wts, sc, rc)
            v = recv_idx[recv_idx >= 0]
            recv_count = torch.bincount(v, minlength=self.E).to(torch.int32)
            return recv_x, recv_s, recv_idx, recv_w, recv_count, (tok, sc, rc, T)

        flat = topk_idx.flatten()
        pair = torch.nonzero(flat >= 0).flatten()                    # (token, k) pairs
        order = pair[torch.argsort(flat[pair] // self.E, stable=True)]
        dest = flat[order] // self.E
        tok = order // TOPK
        sc, rc = self._counts(dest)
        recv_le = self._a2a(flat[order] - dest * self.E, sc, rc)
        rx = self._a2a(x[tok], sc, rc)
        rs = self._a2a(None if x_scale is None else x_scale[tok], sc, rc)
        perm = torch.argsort(recv_le, stable=True)
        le = recv_le[perm]
        recv_count = torch.bincount(le, minlength=self.E)
        start = torch.cumsum(recv_count, 0) - recv_count
        slot = torch.arange(le.numel(), device=x.device) - start[le]
        recv_x = rx.new_zeros(self.E, self.max_m, self.hidden)
        recv_x[le, slot] = rx[perm]
        recv_s = None
        if rs is not None:
            recv_s = rs.new_zeros(self.E, self.max_m, rs.shape[-1])
            recv_s[le, slot] = rs[perm]
        handle = (order, tok, topk_weights.flatten()[order], sc, rc, perm, le, slot, T)
        return recv_x, recv_s, None, None, recv_count.to(torch.int32), handle

    def combine(self, y, handle):
        if self.mode == "normal":
            tok, sc, rc, T = handle
            back = self._a2a(y, rc, sc)
            out = torch.zeros(T, y.shape[-1], dtype=torch.float32, device=y.device)
            return out.index_add_(0, tok, back.float()).to(torch.bfloat16)
        order, tok, w, sc, rc, perm, le, slot, T = handle
        rows = torch.empty(perm.numel(), y.shape[-1], dtype=y.dtype, device=y.device)
        rows[perm] = y[le, slot]
        back = self._a2a(rows, rc, sc)
        out = torch.zeros(T, y.shape[-1], dtype=torch.float32, device=y.device)
        return out.index_add_(0, tok, back.float() * w[:, None]).to(torch.bfloat16)


def _gather(t, group):
    parts = [torch.empty_like(t) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, t.contiguous(), group=group)
    return parts


def fingerprint(x, x_scale, probe):
    """Row identity from the raw bits (int64 wrap-around sum, so it is exact and
    independent of reduction order). x [R, H], x_scale [R, H/128] or None."""
    bits = x.view(torch.int16) if x.dtype == torch.bfloat16 else x.view(torch.uint8)
    out = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    for s in range(0, x.shape[0], 4096):
        out[s:s + 4096] = (bits[s:s + 4096].long() * probe[:x.shape[1]]).sum(-1)
        if x_scale is not None:
            sb = x_scale[s:s + 4096].view(torch.int32).long()
            out[s:s + 4096] += (sb * probe[-sb.shape[1]:]).sum(-1)
    return out


def _lexsort(major, minor):
    i = torch.argsort(minor, stable=True)
    return i[torch.argsort(major[i], stable=True)]


def scale_of(expert_or_rank):
    """Multiplier used to build the combine input: a power of two times (1 + 2^-7),
    so y is exact BF16 but off the FP8 grid (FP8-compressed combine cannot pass)."""
    return torch.exp2((expert_or_rank % 3).float() - 1.0) * (1 + 2 ** -7)


def make_y(mode, E, rank, res, slot0_only=False):
    """Combine input: received rows times a power of two (exact in BF16).
    slot0_only (normal mode): keep only rows whose top-k slot 0 is on this rank, so
    every token has exactly one nonzero contribution."""
    recv_x, recv_s, recv_idx = res[0], res[1], res[2]
    if mode == "normal":
        y = (dequant(recv_x, recv_s) * scale_of(torch.tensor(rank))).to(torch.bfloat16)
        return y * (recv_idx[:, :1] >= 0) if slot0_only else y
    gid = torch.arange(E, device=recv_x.device) + rank * E
    return (dequant(recv_x, recv_s) * scale_of(gid)[:, None, None]).to(torch.bfloat16)


def expected_slot0(mode, E, x, xs, topk_idx):
    """Combine result when only the copy of top-k slot 0 contributes."""
    c = scale_of(topk_idx[:, 0] // E if mode == "normal" else topk_idx[:, 0])
    return (dequant(x, xs) * c[:, None]).to(torch.bfloat16)


def verify(mode, E, rank, group, x, xs, topk_idx, topk_w, res, probe):
    """Dispatch: received multiset == expected (exact)."""
    recv_x, recv_s, recv_idx, recv_w, recv_count, _ = res
    all_fp = torch.cat(_gather(fingerprint(x, xs, probe), group))
    all_idx = torch.cat(_gather(topk_idx, group))
    all_w = torch.cat(_gather(topk_w, group))
    mine = (all_idx >= rank * E) & (all_idx < (rank + 1) * E)
    ok = torch.equal(recv_count.cpu().long(),
                     torch.bincount((all_idx[mine] - rank * E).cpu(), minlength=E))
    if mode == "normal":
        sel = mine.any(1)
        exp_fp = all_fp[sel]
        exp_idx = torch.where(mine[sel], all_idx[sel] - rank * E, -1)
        exp_w = torch.where(mine[sel], all_w[sel], 0.0)
        got_fp = fingerprint(recv_x, recv_s, probe)
        ok &= got_fp.numel() == exp_fp.numel()
        if ok:
            ge, gg = torch.argsort(exp_fp), torch.argsort(got_fp)
            ok &= torch.equal(exp_fp[ge], got_fp[gg])
            ok &= torch.equal(exp_idx[ge], recv_idx[gg].long())
            ok &= torch.allclose(exp_w[ge], recv_w[gg].float())
        return bool(ok)
    t_ids, k_ids = mine.nonzero(as_tuple=True)
    exp_e, exp_fp = all_idx[t_ids, k_ids] - rank * E, all_fp[t_ids]
    valid = torch.arange(recv_x.shape[1], device=x.device)[None, :] < recv_count[:, None].long()
    got_e = torch.arange(E, device=x.device)[:, None].expand_as(valid)[valid]
    got_fp = fingerprint(recv_x[valid], None if recv_s is None else recv_s[valid], probe)
    ok &= got_fp.numel() == exp_fp.numel()
    if ok:
        ia, ib = _lexsort(exp_e, exp_fp), _lexsort(got_e, got_fp)
        ok &= torch.equal(exp_e[ia], got_e[ib]) and torch.equal(exp_fp[ia], got_fp[ib])
    return bool(ok)


def expected_combine(mode, E, x, xs, topk_idx, topk_w):
    xf = dequant(x, xs).to(torch.bfloat16).float()
    if mode == "normal":
        dest = torch.where(topk_idx >= 0, topk_idx // E, -1)
        world = NUM_EXPERTS // E
        hit = torch.zeros(x.shape[0], world + 1, dtype=torch.bool, device=x.device)
        hit.scatter_(1, torch.where(dest >= 0, dest, world), True)
        c = (hit[:, :world].float() * scale_of(torch.arange(world, device=x.device))).sum(1)
        return xf * c[:, None]
    c = (topk_w * scale_of(topk_idx)).sum(1)
    return xf * c[:, None]


def bytes_per_rank(mode, E, topk_idx, tok_bytes, world, rank):
    """(all, remote) payload bytes this rank sends; DeepEP counts local copies by default."""
    if mode == "normal":
        hit = torch.zeros(topk_idx.shape[0], world, dtype=torch.bool, device=topk_idx.device)
        hit.scatter_(1, topk_idx // E, True)
        n_all, n_remote = int(hit.sum()), int(hit.sum() - hit[:, rank].sum())
    else:
        n_all = topk_idx.numel()
        n_remote = int((topk_idx // E != rank).sum())
    return n_all * tok_bytes, n_remote * tok_bytes


def timed(fn, device, group, warmup, iters, flush):
    kind = torch.device(device).type
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        flush.zero_()
        dist.barrier(group=group)
        if kind == "cpu":
            import time
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e6)
            continue
        ev = getattr(torch, kind).Event
        start, end = ev(enable_timing=True), ev(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    t = torch.tensor([statistics.median(times)], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)            # slowest rank
    return t.item()


def load_factory(spec):
    if spec == "ref":
        return RefEP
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
    ap.add_argument("--impl", default="ref", help="'ref' or module:factory of the EP library under test")
    ap.add_argument("--mode", choices=["normal", "ll"], default="normal",
                    help="normal: prefill/training (dedup per rank); ll: low-latency decode")
    ap.add_argument("--dtype", choices=["bf16", "fp8"], default="bf16", help="dispatch payload; combine is BF16")
    ap.add_argument("--tokens", type=int, nargs="+",
                    help="tokens per rank (default: 1K..8K normal; ll uses --users x (--mtp + 1))")
    ap.add_argument("--users", type=int, nargs="+",
                    help="decode: concurrent users per rank (default 1 2 4 8 ... 128)")
    ap.add_argument("--mtp", type=int, nargs="+",
                    help="decode: MTP draft tokens (default 5 6 7); tokens per rank = users x (mtp + 1)")
    ap.add_argument("--routing", choices=["uniform", "zipf"], default="uniform")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--backend", help="default nccl for cuda, gloo for cpu")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--max-rel-err", type=float, default=0.005,
                    help="combine tolerance on the full reduction (BF16 output rounding only)")
    ap.add_argument("--csv", help="write results (rank 0) to this CSV file")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    kind = torch.device(args.device).type
    if kind != "cpu":
        getattr(torch, kind).set_device(local_rank)
        device = torch.device(kind, local_rank)
    else:
        device = torch.device("cpu")
    dist.init_process_group(args.backend or {"cuda": "nccl", "cpu": "gloo"}.get(kind, "hccl"))
    group, rank, world = dist.group.WORLD, dist.get_rank(), dist.get_world_size()
    assert NUM_EXPERTS % world == 0, "world size must divide 256"
    E = NUM_EXPERTS // world
    cases = token_cases(args.tokens, args.users, args.mtp, args.mode == "ll", PREFILL_TOKENS)
    ep = load_factory(args.impl)(group, NUM_EXPERTS, HIDDEN, args.mode, max(t for t, _ in cases))
    probe = torch.randint(1, 1 << 20, (HIDDEN,), generator=torch.Generator().manual_seed(7)).to(device)
    flush = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
    tok_bytes = {"bf16": HIDDEN * 2, "fp8": HIDDEN + HIDDEN // 128 * 4}[args.dtype]

    header = ["case", "op", "mode", "ep", "tokens", "dtype", "latency_us", "GB/s", "GB/s_remote", "rel_err", "pass"]
    if rank == 0:
        print(",".join(header))
    results = []
    md = "N" if args.mode == "normal" else "LL"
    for T, suffix in cases:
        topk_idx, topk_w = make_routing(T, rank, args.routing, args.seed)
        topk_idx, topk_w = topk_idx.to(device), topk_w.to(device)
        g = torch.Generator(device=device).manual_seed(args.seed * 100003 + rank)
        x = torch.randn(T, HIDDEN, generator=g, device=device, dtype=torch.bfloat16)
        xs = None
        if args.dtype == "fp8":
            x, xs = quant_fp8_rows(x)

        res = ep.dispatch(x, xs, topk_idx, topk_w)
        ok_d = verify(args.mode, E, rank, group, x, xs, topk_idx, topk_w, res, probe)
        y = make_y(args.mode, E, rank, res)
        out = ep.combine(y, res[-1])
        ref = expected_combine(args.mode, E, x, xs, topk_idx, topk_w)
        rel = ((out.float() - ref).norm() / ref.norm()).item()
        if args.mode == "normal":
            out_1 = ep.combine(make_y(args.mode, E, rank, res, slot0_only=True), res[-1])
        else:                                    # one-hot weights: only slot 0 counts
            w1 = torch.zeros_like(topk_w)
            w1[:, 0] = 1.0
            res_1 = ep.dispatch(x, xs, topk_idx, w1)
            out_1 = ep.combine(make_y(args.mode, E, rank, res_1), res_1[-1])
            del res_1
        exact = torch.equal(out_1, expected_slot0(args.mode, E, x, xs, topk_idx))
        flags = torch.tensor([int(ok_d), int(rel <= args.max_rel_err and exact)], device=device)
        dist.all_reduce(flags, op=dist.ReduceOp.MIN, group=group)
        relt = torch.tensor([rel], dtype=torch.float64, device=device)
        dist.all_reduce(relt, op=dist.ReduceOp.MAX, group=group)
        if args.no_check:
            flags.fill_(-1)

        handle = res[-1]
        t_d = timed(lambda: ep.dispatch(x, xs, topk_idx, topk_w), device, group,
                    args.warmup, args.iters, flush)
        t_c = timed(lambda: ep.combine(y, handle), device, group, args.warmup, args.iters, flush)

        stats = []
        for tb in (tok_bytes, HIDDEN * 2):
            b = torch.tensor(bytes_per_rank(args.mode, E, topk_idx, tb, world, rank),
                             dtype=torch.float64, device=device)
            dist.all_reduce(b, group=group)
            stats.append((b / world).tolist())                       # mean over ranks
        state = lambda f: "unchecked" if f < 0 else ("yes" if f else "NO")
        for op, lat, (b_all, b_rem), dt, f, err in (
                ("dispatch", t_d, stats[0], args.dtype, int(flags[0]), float("nan")),
                ("combine", t_c, stats[1], "bf16", int(flags[1]), relt.item())):
            case = f"EP{world}-{md}-{op[:4]}-{dt}-T{tag(T)}{suffix}"
            row = [case, op, args.mode, world, T, dt, f"{lat:.2f}", f"{b_all / lat / 1e3:.1f}",
                   f"{b_rem / lat / 1e3:.1f}", f"{err:.4f}", state(f)]
            if rank == 0:
                print(",".join(map(str, row)), flush=True)
            results.append(row)
        del res, y, out, out_1, ref, x, xs

    if args.csv and rank == 0:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(results)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
