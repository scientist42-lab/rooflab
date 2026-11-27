"""L3 Empirical MoE Cache Eviction Benchmark and XShare Skewed Occupancy Analyzer.

Zero external dependencies beyond stdlib + numpy.

Provides verified offline simulators for five expert-cache replacement policies:
  - LRU (recency baseline)
  - S3-FIFO (Yang et al., SOSP 2023: Small + Main + Ghost FIFO with 2-bit freq)
  - SIEVE (Zhang et al., NSDI 2024: single FIFO hand + 1-bit visited flag)
  - Least-Stale (SpecMD-style MRU eviction, Hoang et al. 2026)
  - Belady MIN Oracle (Belady 1966: exact O(N log C) lookahead upper bound)

Also provides MCT1 binary routing trace I/O and XShare skewed-occupancy gamma
decomposition separating static Zipfian routing skew (gamma_skew) from true
token-to-token temporal correlation (gamma_temporal).
"""

from __future__ import annotations

import dataclasses
import heapq
import math
import struct
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# MCT1 Binary Trace Format
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class MCT1Group:
    device_id: int
    n_expert: int
    layers: list[int]
    split: float
    split_sum: float
    group_host_bytes: int
    device_host_bytes: int
    alignment: int
    tensor_expert_bytes: list[int]

    @property
    def expert_bytes(self) -> int:
        return sum(self.tensor_expert_bytes)


@dataclasses.dataclass
class MCT1Record:
    layer: int
    n_used: int
    ids: list[int]

    @property
    def n_tokens(self) -> int:
        return len(self.ids) // self.n_used if self.n_used > 0 else 0


@dataclasses.dataclass
class MCT1Trace:
    n_layer: int
    n_expert_used: int
    groups: list[MCT1Group]
    records: list[MCT1Record]


def write_mct1_trace(path: str | Path, trace: MCT1Trace) -> None:
    """Serialize an MCT1Trace to binary MCT1 format."""
    p = Path(path)
    with p.open("wb") as f:
        f.write(b"MCT1")
        f.write(struct.pack("<III", trace.n_layer, trace.n_expert_used, len(trace.groups)))
        for g in trace.groups:
            f.write(struct.pack("<III", g.device_id, g.n_expert, len(g.layers)))
            if g.layers:
                f.write(struct.pack(f"<{len(g.layers)}I", *g.layers))
            f.write(
                struct.pack(
                    "<ddQQQI",
                    g.split,
                    g.split_sum,
                    g.group_host_bytes,
                    g.device_host_bytes,
                    g.alignment,
                    len(g.tensor_expert_bytes),
                )
            )
            if g.tensor_expert_bytes:
                f.write(struct.pack(f"<{len(g.tensor_expert_bytes)}Q", *g.tensor_expert_bytes))
        for rec in trace.records:
            f.write(struct.pack("<iii", rec.layer, rec.n_used, len(rec.ids)))
            if rec.ids:
                f.write(struct.pack(f"<{len(rec.ids)}i", *rec.ids))


def read_mct1_trace(path: str | Path) -> MCT1Trace:
    """Parse an MCT1 binary MoE router trace file."""
    data = Path(path).read_bytes()
    off = 0
    if len(data) < 16 or data[:4] != b"MCT1":
        raise ValueError(f"Invalid MCT1 header in {path}")
    off += 4
    n_layer, n_expert_used, n_group = struct.unpack_from("<III", data, off)
    off += 12
    groups: list[MCT1Group] = []
    for _ in range(n_group):
        dev_id, n_expert, n_layers = struct.unpack_from("<III", data, off)
        off += 12
        layers = list(struct.unpack_from(f"<{n_layers}I", data, off))
        off += 4 * n_layers
        split, split_sum, g_bytes, d_bytes, align, n_tensors = struct.unpack_from("<ddQQQI", data, off)
        off += 44
        t_bytes = list(struct.unpack_from(f"<{n_tensors}Q", data, off))
        off += 8 * n_tensors
        groups.append(
            MCT1Group(
                device_id=dev_id,
                n_expert=n_expert,
                layers=layers,
                split=split,
                split_sum=split_sum,
                group_host_bytes=g_bytes,
                device_host_bytes=d_bytes,
                alignment=align,
                tensor_expert_bytes=t_bytes,
            )
        )

    records: list[MCT1Record] = []
    n_total = len(data)
    while off + 12 <= n_total:
        il, n_used, n_ids = struct.unpack_from("<iii", data, off)
        off += 12
        if off + 4 * n_ids > n_total:
            break
        ids = list(struct.unpack_from(f"<{n_ids}i", data, off))
        off += 4 * n_ids
        records.append(MCT1Record(layer=il, n_used=n_used, ids=ids))

    return MCT1Trace(
        n_layer=n_layer,
        n_expert_used=n_expert_used,
        groups=groups,
        records=records,
    )


def extract_pooled_access_stream(trace: MCT1Trace, *, max_expert: int | None = None) -> tuple[list[int], int, int]:
    """Flatten an MCT1Trace into a global pooled stream of integer keys (layer * E + expert_id).

    Returns (stream, n_observed_layers, n_expert).
    """
    n_exp = max_expert or (max((g.n_expert for g in trace.groups), default=0))
    if n_exp <= 0:
        n_exp = max((max(r.ids) + 1 for r in trace.records if r.ids), default=1)
    obs_layers: set[int] = set()
    stream: list[int] = []
    for rec in trace.records:
        il = rec.layer
        obs_layers.add(il)
        base = il * n_exp
        for e in rec.ids:
            if 0 <= e < n_exp:
                stream.append(base + e)
    return stream, len(obs_layers), n_exp


def extract_layer_token_experts(trace: MCT1Trace) -> dict[int, list[list[int]]]:
    """Group MCT1Trace records by layer into per-token expert-ID lists [T, k]."""
    by_layer: dict[int, list[list[int]]] = {}
    for rec in trace.records:
        k = rec.n_used
        if k <= 0:
            continue
        lst = by_layer.setdefault(rec.layer, [])
        n_tok = len(rec.ids) // k
        for t in range(n_tok):
            lst.append(rec.ids[t * k : (t + 1) * k])
    return by_layer


# ---------------------------------------------------------------------------
# Five Verified Cache Eviction Policy Simulators
# ---------------------------------------------------------------------------


def _format_sim_result(policy: str, capacity: int, total: int, hits: int, evictions: int) -> dict[str, Any]:
    misses = total - hits
    hit_rate = (100.0 * hits / total) if total > 0 else 0.0
    miss_rate = (100.0 * misses / total) if total > 0 else 0.0
    return {
        "policy": policy,
        "capacity": int(capacity),
        "total_accesses": int(total),
        "hits": int(hits),
        "misses": int(misses),
        "evictions": int(evictions),
        "hit_rate_pct": round(hit_rate, 4),
        "miss_rate_pct": round(miss_rate, 4),
    }


def _validate_capacity(capacity: int) -> int:
    cap = int(capacity)
    if cap < 1:
        raise ValueError(f"capacity must be >= 1 (got {capacity})")
    return cap


def simulate_lru(stream: Sequence[int], capacity: int) -> dict[str, Any]:
    """Exact Least-Recently-Used (LRU) eviction simulator."""
    cap = _validate_capacity(capacity)
    cache: OrderedDict[int, None] = OrderedDict()
    hits = 0
    evictions = 0
    for key in stream:
        if key in cache:
            hits += 1
            cache.move_to_end(key)
        else:
            if len(cache) >= cap:
                cache.popitem(last=False)
                evictions += 1
            cache[key] = None
    return _format_sim_result("lru", cap, len(stream), hits, evictions)


def simulate_least_stale(stream: Sequence[int], capacity: int) -> dict[str, Any]:
    """SpecMD-style Least-Stale (MRU) eviction simulator: evicts most-recently-used key."""
    cap = _validate_capacity(capacity)
    cache: OrderedDict[int, None] = OrderedDict()
    hits = 0
    evictions = 0
    for key in stream:
        if key in cache:
            hits += 1
            cache.move_to_end(key)
        else:
            if len(cache) >= cap:
                cache.popitem(last=True)
                evictions += 1
            cache[key] = None
    return _format_sim_result("least_stale", cap, len(stream), hits, evictions)


def simulate_s3_fifo(
    stream: Sequence[int],
    capacity: int,
    *,
    small_ratio: float = 0.10,
) -> dict[str, Any]:
    """Exact S3-FIFO simulator (Yang et al., SOSP 2023): Small + Main + Ghost FIFO with 2-bit freq."""
    cap = _validate_capacity(capacity)
    if cap == 1:
        c_small = 0
        c_main = 1
    else:
        c_small = max(1, min(cap - 1, int(round(cap * float(small_ratio)))))
        c_main = cap - c_small
    c_ghost = max(1, c_main)

    small_q: deque[int] = deque()
    main_q: deque[int] = deque()
    ghost_q: deque[int] = deque()
    ghost_set: set[int] = set()
    freq: dict[int, int] = {}

    hits = 0
    evictions = 0

    def _evict_main() -> None:
        nonlocal evictions
        while len(main_q) >= c_main:
            x = main_q.popleft()
            fx = freq[x]
            if fx >= 1:
                freq[x] = fx - 1
                main_q.append(x)
            else:
                del freq[x]
                evictions += 1
                return

    def _evict_small() -> None:
        nonlocal evictions
        while len(small_q) >= c_small:
            x = small_q.popleft()
            fx = freq[x]
            if fx >= 1:
                # Promote hot object from Small to Main with reset frequency
                if len(main_q) >= c_main:
                    _evict_main()
                freq[x] = 0
                main_q.append(x)
            else:
                del freq[x]
                evictions += 1
                if x not in ghost_set:
                    if len(ghost_q) >= c_ghost:
                        old_g = ghost_q.popleft()
                        ghost_set.discard(old_g)
                    ghost_q.append(x)
                    ghost_set.add(x)
                return

    for key in stream:
        if key in freq:
            hits += 1
            f_cur = freq[key]
            if f_cur < 3:
                freq[key] = f_cur + 1
            continue

        if key in ghost_set:
            ghost_set.remove(key)
            # Lazy ghost removal from deque on future pops; keep cap bounded cleanly
            if len(main_q) >= c_main:
                _evict_main()
            freq[key] = 0
            main_q.append(key)
        elif c_small > 0:
            if len(small_q) >= c_small:
                _evict_small()
            freq[key] = 0
            small_q.append(key)
        else:
            if len(main_q) >= c_main:
                _evict_main()
            freq[key] = 0
            main_q.append(key)

    return _format_sim_result("s3_fifo", cap, len(stream), hits, evictions)


def simulate_sieve(stream: Sequence[int], capacity: int) -> dict[str, Any]:
    """Exact SIEVE eviction simulator (Zhang et al., NSDI 2024): doubly-linked list + single hand."""
    cap = _validate_capacity(capacity)
    prev_map: dict[int, int | None] = {}
    next_map: dict[int, int | None] = {}
    visited: dict[int, bool] = {}
    head: int | None = None
    tail: int | None = None
    hand: int | None = None

    hits = 0
    evictions = 0

    for key in stream:
        if key in visited:
            hits += 1
            visited[key] = True
            continue

        if len(visited) >= cap:
            cur = hand if hand is not None else tail
            while cur is not None and visited[cur]:
                visited[cur] = False
                cur = prev_map[cur]
                if cur is None:
                    cur = tail
            assert cur is not None
            victim = cur
            hand = prev_map[victim]

            p_v = prev_map[victim]
            n_v = next_map[victim]
            if p_v is not None:
                next_map[p_v] = n_v
            else:
                head = n_v
            if n_v is not None:
                prev_map[n_v] = p_v
            else:
                tail = p_v
            del prev_map[victim]
            del next_map[victim]
            del visited[victim]
            evictions += 1

        # Insert new object at head with visited = False
        visited[key] = False
        prev_map[key] = None
        next_map[key] = head
        if head is not None:
            prev_map[head] = key
        else:
            tail = key
        head = key

    return _format_sim_result("sieve", cap, len(stream), hits, evictions)


def simulate_belady_min(stream: Sequence[int], capacity: int) -> dict[str, Any]:
    """Exact Belady MIN offline optimal lookahead oracle in O(N log C) time."""
    cap = _validate_capacity(capacity)
    n = len(stream)
    inf = n + 1
    next_use = [inf] * n
    last_seen: dict[int, int] = {}
    for i in range(n - 1, -1, -1):
        k = stream[i]
        if k in last_seen:
            next_use[i] = last_seen[k]
        last_seen[k] = i

    cached: set[int] = set()
    latest_next: dict[int, int] = {}
    max_heap: list[tuple[int, int]] = []
    hits = 0
    evictions = 0

    for i, key in enumerate(stream):
        nu = next_use[i]
        if key in cached:
            hits += 1
            latest_next[key] = nu
            heapq.heappush(max_heap, (-nu, key))
            continue

        if len(cached) >= cap:
            while max_heap:
                neg_n, cand = heapq.heappop(max_heap)
                if cand in cached and latest_next.get(cand) == -neg_n:
                    cached.remove(cand)
                    del latest_next[cand]
                    evictions += 1
                    break

        cached.add(key)
        latest_next[key] = nu
        heapq.heappush(max_heap, (-nu, key))

    return _format_sim_result("belady_min", cap, n, hits, evictions)


def run_eviction_showdown(stream: Sequence[int], capacity: int) -> dict[str, Any]:
    """Run all 5 policies on one access stream and report Bacon-style oracle gap metrics."""
    cap = _validate_capacity(capacity)
    results = {
        "lru": simulate_lru(stream, cap),
        "s3_fifo": simulate_s3_fifo(stream, cap),
        "sieve": simulate_sieve(stream, cap),
        "least_stale": simulate_least_stale(stream, cap),
        "belady_min": simulate_belady_min(stream, cap),
    }
    lru_misses = results["lru"]["misses"]
    bel_misses = results["belady_min"]["misses"]
    oracle_reducible = max(0, lru_misses - bel_misses)

    for name, st in results.items():
        st["transfers_vs_lru"] = round(st["misses"] / float(lru_misses), 4) if lru_misses > 0 else 1.0
        st["delta_hit_rate_pp_vs_lru"] = round(st["hit_rate_pct"] - results["lru"]["hit_rate_pct"], 4)
        if oracle_reducible > 0:
            closed = 100.0 * float(lru_misses - st["misses"]) / float(oracle_reducible)
        else:
            closed = 0.0
        st["oracle_gap_closed_pct"] = round(closed, 2)

    online_names = ("lru", "s3_fifo", "sieve", "least_stale")
    best_online = max(online_names, key=lambda p: results[p]["hits"])
    oracle_reduction_x = round(float(lru_misses) / float(bel_misses), 4) if bel_misses > 0 else 1.0

    return {
        "capacity": cap,
        "total_accesses": len(stream),
        "best_online_policy": best_online,
        "lru_to_oracle_transfer_ratio": oracle_reduction_x,
        "policies": results,
    }


# ---------------------------------------------------------------------------
# XShare Skewed Occupancy & Multiplicative Gamma Decomposition
# ---------------------------------------------------------------------------


def analyze_xshare_occupancy(
    token_experts: Sequence[Sequence[int]],
    *,
    expert_count: int,
    experts_active: int,
    batch_sizes: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
    seed: int = 42,
) -> dict[str, Any]:
    """Compare uniform occupancy, XShare skewed occupancy, and empirical E_eff(B).

    Measures the exact multiplicative gamma decomposition:
      (1 - gamma_total) = (1 - gamma_skew) * (1 - gamma_temporal)
    where:
      - E_unif(B)  = E * (1 - (1 - k / E)^B)
      - E_skew(B)  = sum_i [1 - (1 - p_i)^B]   (marginal frequency skew only)
      - E_emp(B)   = mean unique experts across contiguous B-token windows
      - E_shuf(B)  = mean unique experts across shuffled B-token windows (~= E_skew)
    """
    e_cnt = max(1, int(expert_count))
    k_act = max(1, int(experts_active))
    n_tok = len(token_experts)
    if n_tok == 0:
        raise ValueError("token_experts must be non-empty")

    counts = np.zeros(e_cnt, dtype=np.float64)
    for row in token_experts:
        for eid in set(row):
            if 0 <= eid < e_cnt:
                counts[eid] += 1.0
    p_i = np.clip(counts / float(n_tok), 0.0, 1.0)

    # Marginal skew diagnostics (normalized Shannon entropy & top-10% mass)
    p_norm = counts / max(1.0, float(np.sum(counts)))
    nz = p_norm[p_norm > 0.0]
    entropy = -float(np.sum(nz * np.log2(nz))) if nz.size > 0 else 0.0
    max_ent = math.log2(float(e_cnt)) if e_cnt > 1 else 1.0
    top10_n = max(1, int(math.ceil(0.10 * e_cnt)))
    top10_mass = float(np.sum(np.sort(p_norm)[::-1][:top10_n]))

    rng = np.random.default_rng(seed)
    shuf_idx = rng.permutation(n_tok)
    shuf_tokens = [token_experts[int(i)] for i in shuf_idx]

    by_batch: dict[str, dict[str, Any]] = {}
    p_unif = min(1.0, float(k_act) / float(e_cnt))

    for b_raw in batch_sizes:
        b = max(1, int(b_raw))
        n_win = n_tok // b
        if n_win < 1:
            continue
        e_unif = float(e_cnt) * (1.0 - (1.0 - p_unif) ** float(b))
        e_skew = float(np.sum(1.0 - np.power(1.0 - p_i, float(b))))

        emp_sum = 0
        shuf_sum = 0
        for w in range(n_win):
            s0 = w * b
            u_emp: set[int] = set()
            u_shuf: set[int] = set()
            for t in range(s0, s0 + b):
                u_emp.update(token_experts[t])
                u_shuf.update(shuf_tokens[t])
            emp_sum += len(u_emp)
            shuf_sum += len(u_shuf)

        e_emp = float(emp_sum) / float(n_win)
        e_shuf = float(shuf_sum) / float(n_win)

        if b == 1 or e_unif <= float(k_act) + 1e-9:
            g_tot = 0.0
            g_skew = 0.0
            g_temp = 0.0
        else:
            g_tot = 1.0 - (e_emp - float(k_act)) / (e_unif - float(k_act))
            g_skew = 1.0 - (e_skew - float(k_act)) / (e_unif - float(k_act))
            denom_sk = e_skew - float(k_act)
            g_temp = (1.0 - (e_emp - float(k_act)) / denom_sk) if denom_sk > 1e-9 else 0.0

        by_batch[str(b)] = {
            "batch_size": b,
            "n_windows": n_win,
            "e_unif": round(e_unif, 4),
            "e_skew": round(e_skew, 4),
            "e_emp": round(e_emp, 4),
            "e_shuf": round(e_shuf, 4),
            "gamma_total": round(g_tot, 4),
            "gamma_skew": round(g_skew, 4),
            "gamma_temporal": round(g_temp, 4),
            "err_unif_pct": round(100.0 * abs(e_unif - e_emp) / max(1e-9, e_emp), 2),
            "err_skew_pct": round(100.0 * abs(e_skew - e_emp) / max(1e-9, e_emp), 2),
        }

    return {
        "n_tokens": n_tok,
        "expert_count": e_cnt,
        "experts_active": k_act,
        "normalized_entropy": round(entropy / max_ent, 4),
        "top10_pct_expert_mass": round(top10_mass * 100.0, 2),
        "by_batch": by_batch,
    }


def benchmark_mct1_trace(
    trace: MCT1Trace,
    *,
    cache_ratios: Sequence[float] = (0.10, 0.25, 0.40, 0.60),
    batch_sizes: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
    max_pooled_accesses: int | None = None,
) -> dict[str, Any]:
    """Run pooled + per-layer eviction showdowns and cross-layer XShare occupancy on an MCT1Trace."""
    stream, n_obs_layers, n_exp = extract_pooled_access_stream(trace)
    if max_pooled_accesses is not None and len(stream) > max_pooled_accesses:
        stream = stream[: int(max_pooled_accesses)]
    total_unique_slots = max(1, n_obs_layers * n_exp)

    pooled_by_ratio: dict[str, Any] = {}
    for r in cache_ratios:
        cap = max(1, int(round(float(r) * total_unique_slots)))
        pooled_by_ratio[f"{int(round(r * 100))}pct"] = run_eviction_showdown(stream, capacity=cap)

    by_layer = extract_layer_token_experts(trace)
    # Sample representative early, middle, and late layers for fast per-layer & occupancy summary
    sorted_layers = sorted(by_layer.keys())
    occ_by_layer: list[dict[str, Any]] = []
    for il in sorted_layers:
        toks = by_layer[il]
        if len(toks) >= 8:
            occ_by_layer.append(
                analyze_xshare_occupancy(
                    toks,
                    expert_count=n_exp,
                    experts_active=trace.n_expert_used,
                    batch_sizes=batch_sizes,
                )
            )

    # Aggregate mean occupancy metrics across all observed MoE layers
    occ_agg: dict[str, Any] = {}
    if occ_by_layer:
        for b_raw in batch_sizes:
            bk = str(int(b_raw))
            rows = [o["by_batch"][bk] for o in occ_by_layer if bk in o["by_batch"]]
            if not rows:
                continue
            occ_agg[bk] = {
                "batch_size": int(b_raw),
                "n_layers": len(rows),
                "e_unif": round(float(np.mean([x["e_unif"] for x in rows])), 3),
                "e_skew": round(float(np.mean([x["e_skew"] for x in rows])), 3),
                "e_emp": round(float(np.mean([x["e_emp"] for x in rows])), 3),
                "e_shuf": round(float(np.mean([x["e_shuf"] for x in rows])), 3),
                "gamma_total": round(float(np.mean([x["gamma_total"] for x in rows])), 4),
                "gamma_skew": round(float(np.mean([x["gamma_skew"] for x in rows])), 4),
                "gamma_temporal": round(float(np.mean([x["gamma_temporal"] for x in rows])), 4),
                "err_unif_pct": round(float(np.mean([x["err_unif_pct"] for x in rows])), 2),
                "err_skew_pct": round(float(np.mean([x["err_skew_pct"] for x in rows])), 2),
            }

    return {
        "n_layer_header": trace.n_layer,
        "n_observed_moe_layers": n_obs_layers,
        "n_expert": n_exp,
        "n_expert_used": trace.n_expert_used,
        "total_unique_layer_experts": total_unique_slots,
        "mean_normalized_entropy": round(
            float(np.mean([o["normalized_entropy"] for o in occ_by_layer])), 4
        ) if occ_by_layer else 0.0,
        "mean_top10_pct_expert_mass": round(
            float(np.mean([o["top10_pct_expert_mass"] for o in occ_by_layer])), 2
        ) if occ_by_layer else 0.0,
        "pooled_showdown": pooled_by_ratio,
        "occupancy_by_batch": occ_agg,
    }
