"""Cast (arXiv:2612.46239) locality-aware multi-agent co-location simulator over MCT1 MoE traces.

Models the three coupled serving terms from Lim et al. (KAIST, 2026-12-29):
1. Prefix KV retention / eviction (`r_a`) under shared VRAM budget `V_total = V_kv + V_moe`.
2. Missed-prefill demand (`D_prefill`) blocking co-located decode steps (with optional `chunk_tok`).
3. Shared step time (`T_step`) with MoE expert-weight sharing (`sigma_il = |U_il| / sum |ids|`)
   using exact per-group `expert_bytes` from the MCT1 header.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from moe_crf_replay import _ClassLRULayer, parse_mct1


@dataclass(frozen=True)
class AgentProfile:
    agent_id: str
    arrival_rate: float
    prefix_tokens: int
    novel_tokens: int
    decode_tokens: int
    kv_bytes_per_tok: int
    prefix_group_id: str
    trace_records: list[tuple[int, int, np.ndarray]]


@dataclass(frozen=True)
class CalibrationParams:
    t_fixed_ms: float = 0.8
    t_prefill_tok_ms: float = 0.015
    c_swap_ms: float = 0.45
    bw_vram_gb_s: float = 448.0  # RTX 3070 GDDR6 nominal
    bw_ddr5_gb_s: float = 70.0   # 7800X3D dual-channel DDR5-6000 empirical
    share_cpu: float = 0.8
    chunk_tok: int | None = None

    def validate(self) -> None:
        for name, val in (
            ("t_fixed_ms", self.t_fixed_ms),
            ("t_prefill_tok_ms", self.t_prefill_tok_ms),
            ("c_swap_ms", self.c_swap_ms),
            ("bw_vram_gb_s", self.bw_vram_gb_s),
            ("bw_ddr5_gb_s", self.bw_ddr5_gb_s),
            ("share_cpu", self.share_cpu),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val!r}")
        if self.t_fixed_ms < 0 or self.t_prefill_tok_ms < 0 or self.c_swap_ms < 0:
            raise ValueError("Timing parameters must be >= 0")
        if self.bw_vram_gb_s <= 0 or self.bw_ddr5_gb_s <= 0:
            raise ValueError("Bandwidth parameters must be > 0")
        if not (0.0 <= self.share_cpu <= 1.0):
            raise ValueError(f"share_cpu must be in [0, 1], got {self.share_cpu}")
        if self.chunk_tok is not None and self.chunk_tok <= 0:
            raise ValueError(f"chunk_tok must be > 0 or None, got {self.chunk_tok}")


@dataclass(frozen=True)
class CoLocationConfig:
    v_total_mib: int = 4608
    kv_budget_mib: int = 512
    half_life: float = 128.0
    max_swaps: int | None = None
    max_fp_iters: int = 20
    tol: float = 1e-3

    def validate(self) -> None:
        if self.v_total_mib <= 0:
            raise ValueError(f"v_total_mib must be > 0, got {self.v_total_mib}")
        if self.kv_budget_mib < 0 or self.kv_budget_mib >= self.v_total_mib:
            raise ValueError(f"kv_budget_mib must be in [0, v_total_mib), got {self.kv_budget_mib}")
        if not math.isfinite(self.half_life) or self.half_life <= 0.0:
            raise ValueError(f"half_life must be finite and > 0, got {self.half_life!r}")
        if self.max_swaps is not None and self.max_swaps < 0:
            raise ValueError(f"max_swaps must be >= 0 or None, got {self.max_swaps}")
        if self.max_fp_iters <= 0 or not math.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("max_fp_iters must be > 0 and tol must be finite > 0")


@dataclass(frozen=True)
class CastCostBreakdown:
    prefix_retention_by_agent: dict[str, float]
    missed_prefill_ms: float
    decode_block_ms: float
    expert_union_ratio: float
    shared_step_ms: float
    hit_rate: float
    swaps: int
    fp_iters: int
    converged: bool


def _layer_expert_bytes(header: dict[str, Any]) -> dict[int, int]:
    """Return exact per-layer expert byte size from MCT1 groups (never uniform average)."""
    out: dict[int, int] = {}
    for g in header.get("groups", []):
        eb = max(1, int(g.get("expert_bytes", 0)))
        for il in g.get("layers", []):
            out[int(il)] = eb
    if not out:
        raise ValueError("MCT1 header contains no group layer byte sizes")
    return out


def _slots_per_layer_exact(header: dict[str, Any], moe_budget_mib: int) -> dict[int, int]:
    """Allocate MoE cache slots per layer proportionally using each group's exact expert_bytes."""
    if moe_budget_mib <= 0:
        raise ValueError(f"moe_budget_mib must be > 0, got {moe_budget_mib}")
    budget_bytes = moe_budget_mib * 1024 * 1024
    layer_bytes = _layer_expert_bytes(header)
    n_layers = len(layer_bytes)
    per_layer_budget = budget_bytes // max(1, n_layers)
    n_exp_by_layer: dict[int, int] = {}
    for g in header.get("groups", []):
        ne = max(1, int(g.get("n_expert", 1)))
        for il in g.get("layers", []):
            n_exp_by_layer[int(il)] = ne
    return {
        il: min(n_exp_by_layer[il], max(1, per_layer_budget // eb))
        for il, eb in layer_bytes.items()
    }


def compute_expert_union_ratio(batch_ids_per_agent: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """Compute deduplicated expert union `U_il` and sharing ratio `sigma_il = |U_il| / sum |ids|`."""
    total_active = 0
    union_set: set[int] = set()
    for ids in batch_ids_per_agent:
        seen_agent: set[int] = set()
        for raw in ids:
            ix = int(raw)
            if ix >= 0 and ix not in seen_agent:
                seen_agent.add(ix)
                union_set.add(ix)
        total_active += len(seen_agent)
    if not union_set:
        return np.empty(0, dtype=np.int32), 1.0
    union_arr = np.array(sorted(union_set), dtype=np.int32)
    sigma = len(union_set) / max(1, total_active)
    return union_arr, sigma


def _estimate_prefix_retention(
    agents: list[AgentProfile],
    kv_budget_mib: int,
    step_ms: float,
) -> dict[str, float]:
    """Estimate prefix retention `r_a` per agent under byte-weighted KV LRU residency."""
    if kv_budget_mib <= 0:
        return {a.agent_id: 0.0 for a in agents}
    kv_budget_bytes = kv_budget_mib * 1024 * 1024
    # Deduplicate shared prefix groups (co-located agents in the same group share prefix bytes)
    group_prefix_bytes: dict[str, int] = {}
    group_arrival: dict[str, float] = {}
    for a in agents:
        pbytes = max(0, a.prefix_tokens * a.kv_bytes_per_tok)
        group_prefix_bytes[a.prefix_group_id] = max(group_prefix_bytes.get(a.prefix_group_id, 0), pbytes)
        group_arrival[a.prefix_group_id] = group_arrival.get(a.prefix_group_id, 0.0) + max(1e-6, a.arrival_rate)

    # Active working KV traffic over mean residency window (scaled by step_ms)
    step_s = max(1e-4, step_ms / 1000.0)
    total_active_kv = sum(group_prefix_bytes.values()) + sum(
        max(0, (a.novel_tokens + a.decode_tokens) * a.kv_bytes_per_tok) * max(1.0, a.arrival_rate * step_s * 10.0)
        for a in agents
    )
    if total_active_kv <= kv_budget_bytes:
        return {a.agent_id: (1.0 if a.prefix_tokens > 0 else 0.0) for a in agents}

    # Eviction pressure weights survival by group reuse frequency relative to total KV churn
    pressure = kv_budget_bytes / max(1.0, float(total_active_kv))
    max_arr = max(group_arrival.values(), default=1.0)
    out: dict[str, float] = {}
    for a in agents:
        if a.prefix_tokens <= 0:
            out[a.agent_id] = 0.0
            continue
        freq_boost = 0.5 + 0.5 * (group_arrival[a.prefix_group_id] / max(1e-9, max_arr))
        out[a.agent_id] = round(min(1.0, max(0.0, pressure * freq_boost)), 5)
    return out


def simulate_cast_colocation(
    agents: list[AgentProfile],
    header: dict[str, Any],
    cfg: CoLocationConfig,
    cal: CalibrationParams | None = None,
    *,
    slots_override: dict[int, int] | None = None,
) -> CastCostBreakdown:
    """Run Cast 3-term co-location cost model + fixed-point KV/MoE loop over MCT1 traces."""
    if not agents:
        raise ValueError("agents list must not be empty")
    cfg.validate()
    params = cal if cal is not None else CalibrationParams()
    params.validate()

    layer_bytes = _layer_expert_bytes(header)
    moe_budget_mib = cfg.v_total_mib - cfg.kv_budget_mib
    slots = slots_override if slots_override is not None else _slots_per_layer_exact(header, moe_budget_mib)

    # Replay co-located MoE stream across aligned steps
    n_steps = min(len(a.trace_records) for a in agents)
    if n_steps <= 0:
        raise ValueError("All agents must have at least one MCT1 trace record")

    caches: dict[int, _ClassLRULayer] = {}
    hits = misses = swaps = 0
    sigma_sum = 0.0
    step_moe_ms_sum = 0.0
    layer_swap_penalties = 0.0

    bw_vram_b_ms = params.bw_vram_gb_s * 1e6  # GB/s -> B/ms
    bw_ddr5_b_ms = params.bw_ddr5_gb_s * 1e6

    for idx in range(n_steps):
        il = int(agents[0].trace_records[idx][0])
        batch_ids = [a.trace_records[idx][2] for a in agents]
        union_ids, sigma = compute_expert_union_ratio(batch_ids)
        sigma_sum += sigma

        if il not in caches:
            caches[il] = _ClassLRULayer(slots.get(il, 1), half_life=cfg.half_life)
        h, m, s = caches[il].step(union_ids, max_swaps=cfg.max_swaps)
        hits += h
        misses += m
        swaps += s

        eb = layer_bytes.get(il, next(iter(layer_bytes.values())))
        miss_cost_ms = m * ((1.0 - params.share_cpu) * params.c_swap_ms + params.share_cpu * (eb / bw_ddr5_b_ms))
        hit_cost_ms = h * (eb / bw_vram_b_ms)
        step_moe_ms_sum += miss_cost_ms + hit_cost_ms
        layer_swap_penalties += s * params.c_swap_ms

    total_reqs = max(1, hits + misses)
    hit_rate = hits / total_reqs
    avg_sigma = sigma_sum / n_steps
    n_layers = max(1, len(caches))
    moe_per_token_ms = (step_moe_ms_sum / n_steps) * n_layers
    kv_scan_ms = sum(
        (a.prefix_tokens + a.novel_tokens + a.decode_tokens) * a.kv_bytes_per_tok / bw_vram_b_ms
        for a in agents
    )
    shared_step_ms = params.t_fixed_ms + moe_per_token_ms + kv_scan_ms

    # Fixed-point loop coupling prefix retention r_a <-> missed-prefill demand <-> step time
    retention = {a.agent_id: (1.0 if cfg.kv_budget_mib > 0 and a.prefix_tokens > 0 else 0.0) for a in agents}
    converged = False
    iters = 0
    missed_prefill_ms = 0.0
    decode_block_ms = 0.0
    avg_swap_per_step = layer_swap_penalties / n_steps

    for it in range(1, cfg.max_fp_iters + 1):
        iters = it
        p_miss_total = 0.0
        max_single_block = 0.0
        for a in agents:
            p_miss = (1.0 - retention[a.agent_id]) * a.prefix_tokens + a.novel_tokens
            eff_chunk = min(p_miss, float(params.chunk_tok)) if params.chunk_tok is not None else p_miss
            call_prefill_ms = p_miss * params.t_prefill_tok_ms + (avg_swap_per_step if p_miss > 0 else 0.0)
            call_block_ms = eff_chunk * params.t_prefill_tok_ms + (avg_swap_per_step if eff_chunk > 0 else 0.0)
            p_miss_total += call_prefill_ms
            max_single_block = max(max_single_block, call_block_ms)

        missed_prefill_ms = p_miss_total
        decode_block_ms = max_single_block if len(agents) > 1 else 0.0
        eff_step_ms = shared_step_ms + decode_block_ms
        next_ret = _estimate_prefix_retention(agents, cfg.kv_budget_mib, eff_step_ms)
        delta = max(abs(next_ret[k] - retention[k]) for k in retention)
        retention = next_ret
        if delta < cfg.tol:
            converged = True
            break

    return CastCostBreakdown(
        prefix_retention_by_agent=retention,
        missed_prefill_ms=round(missed_prefill_ms, 4),
        decode_block_ms=round(decode_block_ms, 4),
        expert_union_ratio=round(avg_sigma, 5),
        shared_step_ms=round(shared_step_ms, 4),
        hit_rate=round(hit_rate, 6),
        swaps=swaps,
        fp_iters=iters,
        converged=converged,
    )


def run_scenarios_s1_s3(
    header: dict[str, Any],
    records: list[tuple[int, int, np.ndarray]],
    *,
    v_total_mib: int = 4608,
    kv_budget_mib: int = 512,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Run deterministic S1 (shared coding), S2 (disjoint thrash), and S3 (bursty prefill) scenarios."""
    rng = np.random.default_rng(seed)
    n_exp = max(1, int(header["groups"][0]["n_expert"]))
    # S1: 4 agents sharing system prompt + identical trace experts
    s1_agents = [
        AgentProfile(f"coder-{i}", 0.5, 4096, 256, 128, 32768, "sys-coding", records)
        for i in range(4)
    ]
    # S2: 4 agents with disjoint prefix groups + shifted experts
    s2_agents = []
    for i in range(4):
        shift = int(rng.integers(1, max(2, n_exp)))
        shifted = [(il, nu, np.where(ids >= 0, (ids + shift * (i + 1)) % n_exp, ids)) for il, nu, ids in records]
        s2_agents.append(AgentProfile(f"mixed-{i}", 0.5, 4096, 512, 128, 32768, f"grp-{i}", shifted))
    # S3: 1 bursty prefill + 3 steady decode (with and without chunk_tok=256)
    s3_agents = [
        AgentProfile("burst-prefill", 1.0, 8192, 2048, 32, 32768, "burst", records),
        *[AgentProfile(f"decode-{i}", 0.25, 2048, 64, 512, 32768, "decode-grp", records) for i in range(3)],
    ]

    cfg = CoLocationConfig(v_total_mib=v_total_mib, kv_budget_mib=kv_budget_mib)
    return {
        "S1_shared_coding": asdict(simulate_cast_colocation(s1_agents, header, cfg)),
        "S2_disjoint_thrash": asdict(simulate_cast_colocation(s2_agents, header, cfg)),
        "S3_bursty_no_chunk": asdict(simulate_cast_colocation(s3_agents, header, cfg, CalibrationParams(chunk_tok=None))),
        "S3_bursty_chunk_256": asdict(simulate_cast_colocation(s3_agents, header, cfg, CalibrationParams(chunk_tok=256))),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Cast (arXiv:2612.46239) multi-agent co-location simulator over MCT1.")
    ap.add_argument("--trace", required=True, type=pathlib.Path)
    ap.add_argument("--v-total-mib", type=int, default=4608)
    ap.add_argument("--kv-budget-mib", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    header, records = parse_mct1(args.trace)
    res = run_scenarios_s1_s3(
        header, records, v_total_mib=args.v_total_mib, kv_budget_mib=args.kv_budget_mib, seed=args.seed
    )
    print(json.dumps({"trace_name": args.trace.name, "trace_sha256": header["trace_sha256"], "scenarios": res}, indent=2))


if __name__ == "__main__":
    main()
