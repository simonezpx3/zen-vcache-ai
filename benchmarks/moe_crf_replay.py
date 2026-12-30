"""NumPy replay simulator for llama-moe-cache MCT1 traces (CRF decay, swap caps, card mode).

Ref: beads-moe-crf-replay-sweep-topdy (llama.cpp-b13729-eval/src/llama-moe-cache.cpp).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import struct
from collections import OrderedDict
from typing import Any

import numpy as np

_MAX_TRACE_BYTES = 256 * 1024 * 1024


def parse_mct1(path: pathlib.Path) -> tuple[dict[str, Any], list[tuple[int, int, np.ndarray]]]:
    """Parse little-endian MCT1 trace written by llama-moe-cache.cpp."""
    with path.open("rb") as fh:
        data = fh.read(_MAX_TRACE_BYTES + 1)
    size = len(data)
    if size < 16 or size > _MAX_TRACE_BYTES:
        raise ValueError(f"Trace size out of bounds: {size} bytes (allowed 16..{_MAX_TRACE_BYTES})")
    trace_sha256 = hashlib.sha256(data).hexdigest()
    off = 0
    magic = data[off:off + 4]
    off += 4
    if magic != b"MCT1":
        raise ValueError(f"Unexpected trace magic: {magic!r} (expected b'MCT1')")

    n_layer, n_expert_used, n_group = struct.unpack_from("<III", data, off)
    off += 12
    groups: list[dict[str, Any]] = []
    for _ in range(n_group):
        if off + 12 > len(data):
            raise ValueError("Truncated MCT1 group header")
        device_id, n_expert, n_layers = struct.unpack_from("<III", data, off)
        off += 12
        if off + 4 * n_layers + 44 > len(data):
            raise ValueError("Truncated MCT1 group layers/metadata")
        layers = list(struct.unpack_from(f"<{n_layers}I", data, off))
        off += 4 * n_layers
        split, split_sum = struct.unpack_from("<dd", data, off)
        off += 16
        group_host_bytes, device_host_bytes, alignment = struct.unpack_from("<QQQ", data, off)
        off += 24
        (n_tensors,) = struct.unpack_from("<I", data, off)
        off += 4
        if off + 8 * n_tensors > len(data):
            raise ValueError("Truncated MCT1 group tensor table")
        tensor_bytes = list(struct.unpack_from(f"<{n_tensors}Q", data, off))
        off += 8 * n_tensors
        groups.append({
            "device_id": device_id,
            "n_expert": n_expert,
            "layers": layers,
            "split": split,
            "split_sum": split_sum,
            "group_host_bytes": group_host_bytes,
            "device_host_bytes": device_host_bytes,
            "alignment": alignment,
            "expert_bytes": sum(tensor_bytes),
        })

    records: list[tuple[int, int, np.ndarray]] = []
    total_len = len(data)
    while off < total_len:
        if off + 12 > total_len:
            raise ValueError(f"Truncated MCT1 record header at byte offset {off} of {total_len}")
        il, n_used, n_ids = struct.unpack_from("<iii", data, off)
        off += 12
        if il < 0 or n_used < 0 or n_ids < 0:
            raise ValueError(f"Invalid negative MCT1 record field: il={il}, n_used={n_used}, n_ids={n_ids}")
        end = off + 4 * n_ids
        if end > total_len:
            raise ValueError(f"Truncated MCT1 record payload: need {end}, have {total_len}")
        ids = np.frombuffer(data, dtype="<i4", count=n_ids, offset=off).copy()
        off = end
        records.append((il, n_used, ids))

    header = {
        "n_layer": n_layer,
        "n_expert_used": n_expert_used,
        "n_group": n_group,
        "groups": groups,
        "n_records": len(records),
        "trace_sha256": trace_sha256,
    }
    return header, records


def _estimate_slots_per_layer(header: dict[str, Any], cache_mib: int) -> dict[int, int]:
    """Estimate cached expert slots per layer from MCT1 byte sizes and --moe-cache-mib budget."""
    if cache_mib <= 0:
        raise ValueError(f"cache_mib must be > 0, got {cache_mib}")
    if header.get("n_layer", 0) <= 0:
        raise ValueError(f"header['n_layer'] must be > 0, got {header.get('n_layer')}")
    budget_bytes = cache_mib * 1024 * 1024
    per_layer_bytes = sum(
        len(g["layers"]) * max(1, g["expert_bytes"]) for g in header["groups"]
    )
    if per_layer_bytes <= 0:
        raise ValueError("No layer expert byte sizes in MCT1 header")
    avg_expert_bytes = per_layer_bytes / header["n_layer"]
    total_slots = max(header["n_layer"], int(budget_bytes // avg_expert_bytes))
    base_slots = total_slots // max(1, header["n_layer"])
    out: dict[int, int] = {}
    for g in header["groups"]:
        n_exp = g["n_expert"]
        for il in g["layers"]:
            out[il] = min(n_exp, max(1, base_slots))
    return out


class _ClassLRULayer:
    """Faithful ClassLRU + CRF cache matching llama-moe-cache.cpp (n_class=8)."""

    def __init__(self, cap: int, half_life: float, n_class: int = 8) -> None:
        if not math.isfinite(half_life) or half_life <= 0.0:
            raise ValueError(f"half_life must be finite and > 0, got {half_life!r}")
        self.cap = max(1, cap)
        self.half_life = half_life
        self.n_class = n_class
        self.inv_hl = 1.0 / half_life
        self.crf: dict[int, float] = {}
        self.last_use: dict[int, int] = {}
        self.classes: list[OrderedDict[int, None]] = [OrderedDict() for _ in range(n_class)]
        self.in_cache: dict[int, int] = {}
        self.clock = 0

    def _decayed(self, eid: int) -> float:
        d = self.clock - self.last_use.get(eid, self.clock)
        return self.crf.get(eid, 0.0) * (2.0 ** (-d * self.inv_hl))

    def _cls(self, val: float) -> int:
        if val <= 1.0:
            return 0
        return min(self.n_class - 1, math.floor(math.log2(val)))

    def step(self, ids: np.ndarray, max_swaps: int | None = None) -> tuple[int, int, int]:
        self.clock += 1
        hits = 0
        misses = 0
        swaps = 0
        miss_list: list[tuple[float, int]] = []

        # Deduplicate within token-layer batch
        seen_batch: set[int] = set()
        for raw in ids:
            eid = int(raw)
            if eid < 0 or eid in seen_batch:
                continue
            seen_batch.add(eid)
            new_crf = self._decayed(eid) + 1.0
            self.crf[eid] = new_crf
            self.last_use[eid] = self.clock
            new_c = self._cls(new_crf)
            if eid in self.in_cache:
                hits += 1
                old_c = self.in_cache[eid]
                self.classes[old_c].pop(eid, None)
                self.classes[new_c][eid] = None
                self.in_cache[eid] = new_c
            else:
                misses += 1
                miss_list.append((new_crf, eid))

        if not miss_list:
            return hits, misses, swaps

        # Highest-CRF misses admitted first (matches llama-moe-cache.cpp miss admission)
        miss_list.sort(reverse=True)
        for new_crf, eid in miss_list:
            if max_swaps is not None and swaps >= max_swaps:
                break
            if len(self.in_cache) < self.cap:
                c = self._cls(new_crf)
                self.classes[c][eid] = None
                self.in_cache[eid] = c
                swaps += 1
            else:
                victim = None
                victim_c = 0
                best_score = -1.0
                for c in range(self.n_class):
                    scale = 2.0 ** (-c)
                    for cand in self.classes[c]:
                        if cand in seen_batch:
                            continue
                        score = (self.clock - self.last_use.get(cand, 0)) * scale
                        if score > best_score:
                            best_score = score
                            victim = cand
                            victim_c = c
                        break
                if victim is not None:
                    self.classes[victim_c].pop(victim, None)
                    self.in_cache.pop(victim, None)
                    nc = self._cls(new_crf)
                    self.classes[nc][eid] = None
                    self.in_cache[eid] = nc
                    swaps += 1
        return hits, misses, swaps


def simulate_per_layer(
    records: list[tuple[int, int, np.ndarray]],
    slots: dict[int, int],
    half_life: float | dict[int, float],
    max_swaps: int | None = None,
) -> dict[str, Any]:
    caches: dict[int, _ClassLRULayer] = {}
    hits = misses = swaps = 0
    for il, _n_used, ids in records:
        if il not in caches:
            hl = half_life[il] if isinstance(half_life, dict) else half_life
            caches[il] = _ClassLRULayer(slots.get(il, 1), half_life=hl)
        h, m, s = caches[il].step(ids, max_swaps=max_swaps)
        hits += h
        misses += m
        swaps += s
    total = max(1, hits + misses)
    return {
        "hit_rate": round(hits / total, 5),
        "miss_rate": round(misses / total, 5),
        "hits": hits,
        "misses": misses,
        "swaps": swaps,
        "swaps_per_record": round(swaps / max(1, len(records)), 3),
    }


def simulate_card_mode(
    records: list[tuple[int, int, np.ndarray]],
    total_cap: int,
    half_life: float,
    max_swaps: int | None = None,
) -> dict[str, Any]:
    """Cross-layer global pool eviction ('card mode') sharing total VRAM slots across layers."""
    pool = _ClassLRULayer(total_cap, half_life=half_life)
    hits = misses = swaps = 0
    for il, _n_used, ids in records:
        if il < 0:
            raise ValueError(f"Negative layer index in card mode: {il}")
        packed: list[int] = []
        for x in ids:
            ix = int(x)
            if ix < 0:
                continue
            if ix >= 65536:
                raise ValueError(f"Expert index {ix} exceeds 16-bit card-mode packing limit")
            packed.append((il << 16) | ix)
        keys = np.array(packed, dtype=np.int64)
        h, m, s = pool.step(keys, max_swaps=max_swaps)
        hits += h
        misses += m
        swaps += s
    total = max(1, hits + misses)
    return {
        "hit_rate": round(hits / total, 5),
        "miss_rate": round(misses / total, 5),
        "hits": hits,
        "misses": misses,
        "swaps": swaps,
        "swaps_per_record": round(swaps / max(1, len(records)), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay MCT1 MoE trace across CRF decay, swap cap, and card mode.")
    ap.add_argument("--trace", required=True, type=pathlib.Path)
    ap.add_argument("--cache-mib", type=int, default=4608)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--live-stats", default="", help="Optional JSON string with live RTX 3070 tok/s measurements")
    args = ap.parse_args()

    header, records = parse_mct1(args.trace)
    slots = _estimate_slots_per_layer(header, args.cache_mib)
    total_cap = sum(slots.values())

    # Estimate per-layer unique churn to test adaptive per-layer half-life
    layer_uniq: dict[int, set[int]] = {}
    layer_cnt: dict[int, int] = {}
    for il, _n_used, ids in records:
        s = layer_uniq.setdefault(il, set())
        for x in ids:
            ix = int(x)
            if ix >= 0:
                s.add(ix)
                layer_cnt[il] = layer_cnt.get(il, 0) + 1
    churn_vals = [len(layer_uniq[il]) / max(1, layer_cnt[il]) for il in layer_uniq]
    med_churn = float(np.median(churn_vals)) if churn_vals else 0.0
    per_layer_hl = {
        il: (64.0 if (len(layer_uniq[il]) / max(1, layer_cnt[il])) > med_churn else 512.0)
        for il in layer_uniq
    }

    baseline = simulate_per_layer(records, slots, half_life=128.0, max_swaps=None)
    candidates: list[dict[str, Any]] = []
    for hl in (32.0, 64.0, 128.0, 256.0, 512.0, 1024.0):
        res = simulate_per_layer(records, slots, half_life=hl, max_swaps=None)
        candidates.append({"name": f"crf_hl_{int(hl)}", "policy": "per_layer_crf", "half_life": hl, "max_swaps": None, **res})
    adapt = simulate_per_layer(records, slots, half_life=per_layer_hl, max_swaps=None)
    candidates.append({"name": "crf_per_layer_adaptive_64_512", "policy": "per_layer_adaptive", "half_life": "64/512", "max_swaps": None, **adapt})
    for cap in (1, 2, 4):
        res = simulate_per_layer(records, slots, half_life=128.0, max_swaps=cap)
        candidates.append({"name": f"crf_hl128_maxswap_{cap}", "policy": "per_layer_swap_cap", "half_life": 128.0, "max_swaps": cap, **res})
    for hl in (128.0, 256.0, 512.0):
        res = simulate_card_mode(records, total_cap=total_cap, half_life=hl, max_swaps=None)
        candidates.append({"name": f"card_mode_hl_{int(hl)}", "policy": "cross_layer_card", "half_life": hl, "max_swaps": None, **res})

    best = max(candidates, key=lambda c: (c["hit_rate"], -c["swaps"]))
    hl_candidates = [c for c in candidates if c["policy"] == "per_layer_crf"]
    best_hl_row = max(hl_candidates, key=lambda c: c["hit_rate"])

    report = {
        "trace_name": args.trace.name,
        "trace_sha256": header["trace_sha256"],
        "cache_mib": args.cache_mib,
        "header": header,
        "avg_slots_per_layer": round(total_cap / max(1, len(slots)), 2),
        "total_slots": total_cap,
        "baseline_half_life": 128.0,
        "baseline_hit_rate": baseline["hit_rate"],
        "baseline_miss_rate": baseline["miss_rate"],
        "baseline_swaps": baseline["swaps"],
        "best_crf_half_life": best_hl_row["half_life"],
        "best_candidate": best,
        "delta_vs_baseline_pp": round((best["hit_rate"] - baseline["hit_rate"]) * 100.0, 3),
        "candidates": candidates,
    }
    if args.live_stats:
        parsed_stats = json.loads(args.live_stats)
        if not isinstance(parsed_stats, dict):
            raise ValueError("--live-stats must decode to a JSON object")
        report["live_rtx3070"] = parsed_stats

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "baseline_hit_rate": report["baseline_hit_rate"],
        "best_crf_half_life": report["best_crf_half_life"],
        "best_candidate": best["name"],
        "best_hit_rate": best["hit_rate"],
        "delta_pp": report["delta_vs_baseline_pp"],
        "n_candidates": len(candidates),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
