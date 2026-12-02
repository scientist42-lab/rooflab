"""TDD tests for L3 MoE Cache Eviction Showdown (LRU, S3-FIFO, SIEVE, Least-Stale, Belady MIN)
and XShare skewed vs uniform expert occupancy & gamma decomposition.

100% synthetic/self-contained (zero private host paths, zero GPU runs).
"""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path


def _weighted_sample_without_replacement(
    rng: random.Random, n_items: int, weights: list[float], k: int
) -> list[int]:
    avail = list(range(n_items))
    w_avail = list(weights)
    picked: list[int] = []
    for _ in range(k):
        tot = sum(w_avail)
        r = rng.random() * tot
        acc = 0.0
        idx = len(avail) - 1
        for i, w in enumerate(w_avail):
            acc += w
            if r <= acc:
                idx = i
                break
        picked.append(avail.pop(idx))
        w_avail.pop(idx)
    return picked

from rooflab.moe_cache_benchmark import (
    MCT1Group,
    MCT1Record,
    MCT1Trace,
    analyze_xshare_occupancy,
    read_mct1_trace,
    run_eviction_showdown,
    simulate_belady_min,
    simulate_class_lru_w4,
    simulate_least_stale,
    simulate_lru,
    simulate_s3_fifo,
    simulate_sieve,
    write_mct1_trace,
)


class TestMoECacheSimulators(unittest.TestCase):
    def test_belady_dominates_all_online_policies(self) -> None:
        rng = random.Random(42)
        # Zipf-like skewed stream with occasional one-hit-wonder scans
        hot = [rng.randrange(0, 12) for _ in range(800)]
        cold = [rng.randrange(12, 200) for _ in range(200)]
        stream: list[int] = []
        hi, ci = 0, 0
        for step in range(1000):
            if step % 5 == 0 and ci < len(cold):
                stream.append(cold[ci])
                ci += 1
            else:
                stream.append(hot[hi % len(hot)])
                hi += 1

        for cap in (4, 8, 16, 32):
            res = run_eviction_showdown(stream, capacity=cap)
            self.assertEqual(
                set(res["policies"].keys()),
                {"lru", "s3_fifo", "sieve", "least_stale", "class_lru_w4", "belady_min"},
            )
            belady_hits = res["policies"]["belady_min"]["hits"]
            for name, stats in res["policies"].items():
                self.assertEqual(stats["hits"] + stats["misses"], len(stream))
                self.assertLessEqual(
                    stats["hits"],
                    belady_hits,
                    msg=f"{name} exceeded Belady MIN oracle at cap={cap}",
                )
            json.dumps(res, allow_nan=False)

    def test_s3_fifo_sieve_and_class_lru_w4_resist_scan_pollution_vs_lru(self) -> None:
        # Classic scan-pollution workload: 8 hot experts repeatedly accessed,
        # interrupted by a burst of 12 one-hit-wonder cold experts; cache cap=10.
        hot_set = list(range(8))
        stream: list[int] = []
        next_cold = 100
        for _ in range(15):
            # 3 hot passes (warm frequency >= 2)
            for _ in range(3):
                stream.extend(hot_set)
            # 12 one-hit-wonder cold keys (each seen exactly once)
            for _ in range(12):
                stream.append(next_cold)
                next_cold += 1

        lru = simulate_lru(stream, capacity=10)
        s3 = simulate_s3_fifo(stream, capacity=10)
        sieve = simulate_sieve(stream, capacity=10)
        w4 = simulate_class_lru_w4(stream, capacity=10, w4_guard=True)
        bel = simulate_belady_min(stream, capacity=10)

        self.assertGreater(s3["hit_rate_pct"], lru["hit_rate_pct"] + 5.0)
        self.assertGreater(sieve["hit_rate_pct"], lru["hit_rate_pct"] + 3.0)
        self.assertGreater(w4["hit_rate_pct"], lru["hit_rate_pct"] + 10.0)
        self.assertGreater(w4["admit_rejected"], 100)
        self.assertLess(w4["uploads"], lru["misses"] * 0.5)
        self.assertGreaterEqual(bel["hit_rate_pct"], w4["hit_rate_pct"])
        self.assertGreaterEqual(bel["hit_rate_pct"], s3["hit_rate_pct"])

    def test_class_lru_w4_retained_crf_and_ghost_rescue_on_zipf_shift(self) -> None:
        # Small-universe skewed MoE workload (64 experts, cap=12) with one-hit tail noise:
        # retained CRF + W4 admission guard must beat plain LRU and avoid scan evictions.
        rng = random.Random(314)
        e_cnt = 64
        probs = [1.0 / ((i + 1) ** 1.15) for i in range(e_cnt)]
        stream = rng.choices(range(e_cnt), weights=probs, k=3000)

        lru = simulate_lru(stream, capacity=12)
        s3 = simulate_s3_fifo(stream, capacity=12)
        w4 = simulate_class_lru_w4(stream, capacity=12, w4_guard=True, clock_stride=4)
        bel = simulate_belady_min(stream, capacity=12)

        self.assertGreater(w4["hit_rate_pct"], lru["hit_rate_pct"] + 5.0)
        self.assertGreaterEqual(w4["hit_rate_pct"], s3["hit_rate_pct"] - 1.0)
        self.assertGreaterEqual(bel["hit_rate_pct"], w4["hit_rate_pct"])
        json.dumps(w4, allow_nan=False)

    def test_least_stale_beats_lru_on_cyclic_thrash_loop(self) -> None:
        # Classic Belady/MRU cyclic loop of length C+1 = 5 with capacity C = 4:
        # LRU gets 0% steady hits; Least-Stale (MRU) retains 3/5 items -> >50% hit rate!
        loop = [0, 1, 2, 3, 4] * 40
        lru = simulate_lru(loop, capacity=4)
        ls = simulate_least_stale(loop, capacity=4)
        bel = simulate_belady_min(loop, capacity=4)

        self.assertEqual(lru["hits"], 0)
        self.assertGreater(ls["hit_rate_pct"], 50.0)
        self.assertGreaterEqual(bel["hit_rate_pct"], ls["hit_rate_pct"])

    def test_mct1_binary_roundtrip_and_validation(self) -> None:
        tr = MCT1Trace(
            n_layer=2,
            n_expert_used=2,
            groups=[
                MCT1Group(
                    device_id=0,
                    n_expert=16,
                    layers=[0, 1],
                    split=1.0,
                    split_sum=1.0,
                    group_host_bytes=1024,
                    device_host_bytes=1024,
                    alignment=32,
                    tensor_expert_bytes=[64, 64, 64],
                )
            ],
            records=[
                MCT1Record(layer=0, n_used=2, ids=[1, 3, 1, 4]),
                MCT1Record(layer=1, n_used=2, ids=[2, 5, 2, 6]),
            ],
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "synth.mct1"
            write_mct1_trace(p, tr)
            rt = read_mct1_trace(p)
            self.assertEqual(rt.n_layer, 2)
            self.assertEqual(rt.n_expert_used, 2)
            self.assertEqual(len(rt.groups), 1)
            self.assertEqual(rt.groups[0].n_expert, 16)
            self.assertEqual(len(rt.records), 2)
            self.assertEqual(rt.records[0].ids, [1, 3, 1, 4])
            self.assertEqual(rt.records[1].n_tokens, 2)

        with self.assertRaises(ValueError):
            simulate_lru([1, 2, 3], capacity=0)


class TestXShareSkewedOccupancy(unittest.TestCase):
    def test_uniform_vs_skewed_vs_temporally_correlated_gamma(self) -> None:
        rng = random.Random(101)
        e_cnt, k_act, n_tok = 64, 4, 2000

        # 1) Pure i.i.d. uniform routing -> E_emp ~= E_skew ~= E_unif, all gammas near 0
        unif_toks = [rng.sample(range(e_cnt), k_act) for _ in range(n_tok)]
        res_u = analyze_xshare_occupancy(unif_toks, expert_count=e_cnt, experts_active=k_act, batch_sizes=(1, 4, 8))
        b8_u = res_u["by_batch"]["8"]
        self.assertAlmostEqual(b8_u["e_emp"], b8_u["e_unif"], delta=2.0)
        self.assertAlmostEqual(b8_u["gamma_total"], 0.0, delta=0.08)
        self.assertAlmostEqual(b8_u["gamma_skew"], 0.0, delta=0.05)

        # 2) Pure i.i.d. Zipf-skewed routing -> E_emp ~= E_skew < E_unif -> gamma_skew > 0, gamma_temporal ~= 0
        raw_w = [1.0 / ((i + 1) ** 1.15) for i in range(e_cnt)]
        w_sum = sum(raw_w)
        weights = [w / w_sum for w in raw_w]
        skew_toks = [_weighted_sample_without_replacement(rng, e_cnt, weights, k_act) for _ in range(n_tok)]
        res_s = analyze_xshare_occupancy(skew_toks, expert_count=e_cnt, experts_active=k_act, batch_sizes=(1, 4, 8, 16))
        b8_s = res_s["by_batch"]["8"]
        self.assertLess(b8_s["e_skew"], b8_s["e_unif"] - 3.0)
        self.assertAlmostEqual(b8_s["e_emp"], b8_s["e_skew"], delta=1.5)
        self.assertGreater(b8_s["gamma_skew"], 0.15)
        self.assertAlmostEqual(b8_s["gamma_temporal"], 0.0, delta=0.08)

        # 3) Sticky temporally correlated routing (Markov repeat p=0.8) -> gamma_temporal >> 0
        sticky_toks: list[list[int]] = []
        cur = rng.sample(range(e_cnt), k_act)
        for _ in range(n_tok):
            if rng.random() > 0.8:
                cur = rng.sample(range(e_cnt), k_act)
            sticky_toks.append(list(cur))
        res_t = analyze_xshare_occupancy(sticky_toks, expert_count=e_cnt, experts_active=k_act, batch_sizes=(1, 4, 8))
        b8_t = res_t["by_batch"]["8"]
        self.assertLess(b8_t["e_emp"], b8_t["e_skew"] - 8.0)
        self.assertGreater(b8_t["gamma_temporal"], 0.50)
        self.assertGreater(b8_t["gamma_total"], 0.50)
        # Verify exact multiplicative decomposition: (1 - gamma_total) == (1 - gamma_skew)*(1 - gamma_temporal)
        lhs = 1.0 - b8_t["gamma_total"]
        rhs = (1.0 - b8_t["gamma_skew"]) * (1.0 - b8_t["gamma_temporal"])
        self.assertAlmostEqual(lhs, rhs, places=3)
        json.dumps(res_t, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
