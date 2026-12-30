"""Unit tests for benchmarks/moe_crf_replay.py."""
from __future__ import annotations

import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

BENCH_DIR = pathlib.Path(__file__).resolve().parent.parent / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from moe_crf_replay import (
    _ClassLRULayer,
    _estimate_slots_per_layer,
    parse_mct1,
    simulate_card_mode,
    simulate_per_layer,
)


def _build_mct1(records: list[tuple[int, int, list[int]]]) -> bytes:
    buf = bytearray(b"MCT1")
    buf += struct.pack("<III", 2, 2, 1)  # n_layer=2, n_expert_used=2, n_group=1
    buf += struct.pack("<III", 0, 8, 2)  # device_id=0, n_expert=8, n_layers=2
    buf += struct.pack("<II", 0, 1)  # layer ids
    buf += struct.pack("<dd", 1.0, 1.0)
    buf += struct.pack("<QQQ", 8 * 1024 * 1024, 0, 256)
    buf += struct.pack("<I", 1)
    buf += struct.pack("<Q", 1024 * 1024)
    for il, n_used, ids in records:
        buf += struct.pack("<iii", il, n_used, len(ids))
        for x in ids:
            buf += struct.pack("<i", x)
    return bytes(buf)


class TestMoeCrfReplay(unittest.TestCase):
    def test_duplicate_eid_deduplicated_within_step(self) -> None:
        layer = _ClassLRULayer(cap=2, half_life=64.0)
        hits, misses, swaps = layer.step(np.array([3, 3, 3, 5, 5], dtype=np.int32))
        self.assertEqual((hits, misses, swaps), (0, 2, 2))
        self.assertEqual(len(layer.in_cache), 2)
        self.assertEqual(sum(len(c) for c in layer.classes), 2)

    def test_invalid_half_life_and_budget_rejected(self) -> None:
        for bad_hl in (0.0, -5.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                _ClassLRULayer(cap=2, half_life=bad_hl)
        with self.assertRaises(ValueError):
            _estimate_slots_per_layer({"n_layer": 2, "groups": []}, cache_mib=0)
        with self.assertRaises(ValueError):
            _estimate_slots_per_layer({"n_layer": 0, "groups": []}, cache_mib=1024)

    def test_parse_mct1_valid_and_negative_ids_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "ok.mct1"
            p.write_bytes(_build_mct1([(0, 2, [1, 2]), (1, 2, [3, 4])]))
            hdr, recs = parse_mct1(p)
            self.assertEqual(hdr["n_layer"], 2)
            self.assertEqual(len(recs), 2)
            res = simulate_per_layer(recs, {0: 2, 1: 2}, half_life=128.0)
            self.assertEqual(res["swaps"], 4)

            bad = pathlib.Path(td) / "neg.mct1"
            raw = bytearray(_build_mct1([]))
            raw += struct.pack("<iii", 0, 2, -1)
            bad.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                parse_mct1(bad)

    def test_card_mode_packing_bounds(self) -> None:
        with self.assertRaises(ValueError):
            simulate_card_mode([(0, 1, np.array([65536], dtype=np.int32))], total_cap=4, half_life=64.0)
        with self.assertRaises(ValueError):
            simulate_card_mode([(-1, 1, np.array([1], dtype=np.int32))], total_cap=4, half_life=64.0)

    def test_stale_high_class_eviction_and_no_self_evict(self) -> None:
        layer = _ClassLRULayer(cap=2, half_life=64.0)
        # Warm eid=10 into high class
        for _ in range(40):
            layer.step(np.array([10], dtype=np.int32))
        self.assertGreaterEqual(layer.in_cache[10], 4)
        # Advance clock with other traffic so eid=10 goes cold while eid=20 is hot in class 0
        for _ in range(300):
            layer.step(np.array([20], dtype=np.int32))
        # Request active eid=20 plus new misses 30 and 40: 20 and 30 must not be evicted over dead 10
        layer.step(np.array([20, 30, 40], dtype=np.int32))
        self.assertIn(20, layer.in_cache)
        self.assertNotIn(10, layer.in_cache)

    def test_empty_groups_and_truncated_stream_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _estimate_slots_per_layer({"n_layer": 2, "groups": []}, cache_mib=1024)
        with tempfile.TemporaryDirectory() as td:
            trunc = pathlib.Path(td) / "trunc.mct1"
            raw = bytearray(_build_mct1([]))
            raw += struct.pack("<iii", 0, 2, 10)  # declares 10 ids with 0 bytes following
            trunc.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                parse_mct1(trunc)
            # Valid trace computes single-read sha256 in header
            ok = pathlib.Path(td) / "ok2.mct1"
            ok.write_bytes(_build_mct1([(0, 1, [1])]))
            hdr, _ = parse_mct1(ok)
            self.assertEqual(len(hdr["trace_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
