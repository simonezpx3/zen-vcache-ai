"""Unit tests for benchmarks/cast_coloc_sim.py (Cast arXiv:2612.46239 SDD acceptance criteria)."""
from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

BENCH_DIR = pathlib.Path(__file__).resolve().parent.parent / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from cast_coloc_sim import (
    AgentProfile,
    CalibrationParams,
    CoLocationConfig,
    compute_expert_union_ratio,
    run_scenarios_s1_s3,
    simulate_cast_colocation,
)
from moe_crf_replay import _estimate_slots_per_layer, simulate_per_layer


def _sample_header_and_records() -> tuple[dict, list[tuple[int, int, np.ndarray]]]:
    header = {
        "n_layer": 2,
        "n_expert_used": 2,
        "n_group": 1,
        "groups": [
            {
                "device_id": 0,
                "n_expert": 16,
                "layers": [0, 1],
                "expert_bytes": 4 * 1024 * 1024,
            }
        ],
    }
    records = [
        (0, 2, np.array([1, 2], dtype=np.int32)),
        (1, 2, np.array([3, 4], dtype=np.int32)),
        (0, 2, np.array([1, 5], dtype=np.int32)),
        (1, 2, np.array([3, 6], dtype=np.int32)),
        (0, 2, np.array([1, 2], dtype=np.int32)),
        (1, 2, np.array([3, 4], dtype=np.int32)),
    ]
    return header, records


class TestCastColocSim(unittest.TestCase):
    def test_single_agent_degeneracy_matches_simulate_per_layer(self) -> None:
        header, records = _sample_header_and_records()
        slots = _estimate_slots_per_layer(header, cache_mib=32)
        baseline = simulate_per_layer(records, slots, half_life=128.0)
        agent = AgentProfile("solo", 1.0, 0, 0, 64, 0, "g0", records)
        cfg = CoLocationConfig(v_total_mib=32, kv_budget_mib=0, half_life=128.0)
        out = simulate_cast_colocation([agent], header, cfg, slots_override=slots)
        self.assertAlmostEqual(out.hit_rate, baseline["hit_rate"], places=5)
        self.assertAlmostEqual(out.expert_union_ratio, 1.0, places=6)
        self.assertEqual(out.decode_block_ms, 0.0)
        self.assertTrue(out.converged)

    def test_weight_sharing_monotonicity_identical_vs_disjoint(self) -> None:
        header, records = _sample_header_and_records()
        a1 = AgentProfile("a1", 0.5, 1024, 128, 64, 16384, "shared", records)
        a2 = AgentProfile("a2", 0.5, 1024, 128, 64, 16384, "shared", records)
        disjoint_recs = [(il, nu, ids + 8) for il, nu, ids in records]
        b2 = AgentProfile("b2", 0.5, 1024, 128, 64, 16384, "other", disjoint_recs)

        cfg = CoLocationConfig(v_total_mib=512, kv_budget_mib=128)
        solo = simulate_cast_colocation([a1], header, cfg)
        ident = simulate_cast_colocation([a1, a2], header, cfg)
        disj = simulate_cast_colocation([a1, b2], header, cfg)

        self.assertAlmostEqual(ident.expert_union_ratio, 0.5, places=5)
        self.assertAlmostEqual(disj.expert_union_ratio, 1.0, places=5)
        self.assertLess(ident.shared_step_ms / 2.0, solo.shared_step_ms)
        self.assertLess(ident.shared_step_ms, disj.shared_step_ms)

    def test_scenarios_s1_s3_and_chunked_prefill_reduces_decode_block(self) -> None:
        header, records = _sample_header_and_records()
        res = run_scenarios_s1_s3(header, records, v_total_mib=256, kv_budget_mib=128, seed=7)
        self.assertLess(res["S1_shared_coding"]["expert_union_ratio"], res["S2_disjoint_thrash"]["expert_union_ratio"])
        self.assertLess(res["S3_bursty_chunk_256"]["decode_block_ms"], res["S3_bursty_no_chunk"]["decode_block_ms"])
        for name, row in res.items():
            self.assertTrue(row["converged"], f"{name} did not converge")
            self.assertLessEqual(row["fp_iters"], 20)

    def test_invalid_configs_rejected(self) -> None:
        header, records = _sample_header_and_records()
        a = AgentProfile("a", 1.0, 128, 32, 32, 1024, "g", records)
        for bad_cfg in (
            CoLocationConfig(v_total_mib=0, kv_budget_mib=0),
            CoLocationConfig(v_total_mib=256, kv_budget_mib=-1),
            CoLocationConfig(v_total_mib=256, kv_budget_mib=256),
            CoLocationConfig(v_total_mib=256, kv_budget_mib=64, half_life=float("nan")),
            CoLocationConfig(v_total_mib=256, kv_budget_mib=64, half_life=0.0),
        ):
            with self.assertRaises(ValueError):
                simulate_cast_colocation([a], header, bad_cfg)
        with self.assertRaises(ValueError):
            simulate_cast_colocation([a], header, CoLocationConfig(), CalibrationParams(chunk_tok=0))
        arr, sig = compute_expert_union_ratio([np.array([1, 2]), np.array([1, 2])])
        self.assertEqual(arr.tolist(), [1, 2])
        self.assertAlmostEqual(sig, 0.5)


if __name__ == "__main__":
    unittest.main()
