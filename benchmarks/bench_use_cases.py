"""Offline benchmark harness for practical tool-routing use cases.

Measures wall-clock latency (`mean_ms`, `p50_ms`, `p95_ms`), throughput (`ops_per_sec`),
isolated `tracemalloc` peak memory (`peak_memory_kb`) after `gc.collect()`, `1x` vs `2x`
trace-volume scaling, and deterministic quality metrics comparing Switchcraft against fair
apples-to-apples baselines.

All trace fixture generation, JSON parsing, and pre-shift baseline fitting happen strictly
outside the timed loops.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
from math import fsum
import platform
import sys
import time
import tracemalloc
from typing import Any, Callable

from routing.calibrate import Calibration, calibrate
from routing.data import parse
from routing.policy import profile, tune

from use_cases import (
    budget_frontier_planner,
    pricing_and_drift_recalibration,
    shadow_rollout_regret_audit,
)
from use_cases._common import require_int, round_metrics


def _percentile(sorted_values: list[float], fraction: float) -> float:
    """Compute linear-interpolated percentile on a non-empty sorted list."""
    if not sorted_values:
        raise ValueError("cannot compute percentile of empty sample")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * fraction
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return sorted_values[low]
    weight = pos - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def _measure_callable(
    fn: Callable[[], Any],
    *,
    runs: int,
    warmup: int,
    validator: Callable[[Any], None],
    measure_memory: bool = True,
) -> tuple[dict[str, float], Any]:
    """Time `fn` cleanly without tracemalloc active, then optionally measure cold-heap peak memory."""
    last_result: Any = None
    for _ in range(warmup):
        res = fn()
        validator(res)
        last_result = res

    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        res = fn()
        t1 = time.perf_counter()
        validator(res)
        elapsed_ms = (t1 - t0) * 1000.0
        if elapsed_ms <= 0.0:
            elapsed_ms = 1e-6
        samples_ms.append(elapsed_ms)
        last_result = res

    samples_ms.sort()
    mean_ms = fsum(samples_ms) / len(samples_ms)
    p50_ms = _percentile(samples_ms, 0.50)
    p95_ms = max(p50_ms, _percentile(samples_ms, 0.95))
    ops_per_sec = 1000.0 / mean_ms

    stats: dict[str, float] = {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(ops_per_sec, 2),
    }

    if measure_memory:
        # Collect garbage before starting isolated tracemalloc so peak_memory_kb is reproducible
        # regardless of prior warmup iteration count or CPython freelist state.
        was_tracing = tracemalloc.is_tracing()
        if was_tracing:
            tracemalloc.stop()
        gc.collect()
        tracemalloc.start()
        try:
            mem_res = fn()
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
            if was_tracing:
                tracemalloc.start()
        validator(mem_res)
        stats["peak_memory_kb"] = round(peak_bytes / 1024.0, 2)

    return stats, last_result


def _scaled_run_count(runs: int) -> int:
    """Choose scaled workload run count without ever exceeding `runs` (e.g. runs=1 -> 1)."""
    return min(runs, max(2, runs // 2))


def _bench_budget_frontier(runs: int, seed: int, warmup: int, scale_factor: int) -> dict[str, Any]:
    budgets = list(budget_frontier_planner.DEFAULT_BUDGETS)
    doc_1x = budget_frontier_planner.build_support_desk_traces(seed=seed, scale=1)
    splits_1x = parse(doc_1x)
    doc_kx = budget_frontier_planner.build_support_desk_traces(seed=seed, scale=scale_factor)
    splits_kx = parse(doc_kx)

    def _validate_core(out: dict[str, Any]) -> None:
        if len(out["tiers"]) != len(budgets) or not out["pareto_frontier"]:
            raise AssertionError("frontier benchmark returned invalid result")

    def _validate_baseline(out: dict[str, Any]) -> None:
        if len(out["tiers"]) != len(budgets):
            raise AssertionError("baseline frontier benchmark returned invalid result")

    sol_1x, sol_res = _measure_callable(
        lambda: budget_frontier_planner.run_switchcraft_frontier(
            splits_1x, doc_1x["prices"], budgets, min_recall=0.70, min_coverage=0.40
        ),
        runs=runs,
        warmup=warmup,
        validator=_validate_core,
        measure_memory=True,
    )
    base_1x, base_res = _measure_callable(
        lambda: budget_frontier_planner.run_unit_price_heuristic_frontier(
            splits_1x, doc_1x["prices"], budgets, min_recall=0.70, min_coverage=0.40
        ),
        runs=runs,
        warmup=warmup,
        validator=_validate_baseline,
        measure_memory=True,
    )
    scaled_runs = _scaled_run_count(runs)
    scaled_warmup = min(1, warmup)
    sol_kx, _ = _measure_callable(
        lambda: budget_frontier_planner.run_switchcraft_frontier(
            splits_kx, doc_kx["prices"], budgets, min_recall=0.70, min_coverage=0.40
        ),
        runs=scaled_runs,
        warmup=scaled_warmup,
        validator=_validate_core,
        measure_memory=False,
    )

    feasible_sol = [t for t in sol_res["tiers"] if t["feasible"]]
    base_by_budget = {t["budget"]: t for t in base_res["tiers"] if t["feasible"]}
    matched_gains: list[float] = []
    matched_savings: list[float] = []
    for tier in feasible_sol:
        b = tier["budget"]
        if b in base_by_budget:
            ad_tm = tier["test_metrics"]
            base_tm = base_by_budget[b]["test_metrics"]
            matched_gains.append(ad_tm["routing_accuracy"] - base_tm["routing_accuracy"])
            if base_tm["mean_cost"] and base_tm["mean_cost"] > 0:
                matched_savings.append((1.0 - ad_tm["mean_cost"] / base_tm["mean_cost"]) * 100.0)

    best = sol_res["best_operating_point"]
    quality = round_metrics(
        {
            "feasible_tiers_switchcraft": len(feasible_sol),
            "feasible_tiers_baseline": base_res["feasible_count"],
            "pareto_points": len(sol_res["pareto_frontier"]),
            "verbosity_rank_inversions": len(sol_res["verbosity_rank_inversions"]),
            "best_routing_accuracy": best["test_metrics"]["routing_accuracy"] if best else None,
            "best_decisive_accuracy": best["test_metrics"]["decisive_accuracy"] if best else None,
            "best_mean_cost_usd": best["test_metrics"]["mean_cost"] if best else None,
            "mean_routing_accuracy_gain_vs_baseline": (
                fsum(matched_gains) / len(matched_gains) if matched_gains else None
            ),
            "mean_cost_savings_vs_baseline_pct": (
                fsum(matched_savings) / len(matched_savings) if matched_savings else None
            ),
        }
    )

    return {
        "slug": budget_frontier_planner.SLUG,
        "title": budget_frontier_planner.TITLE,
        "runs": runs,
        **sol_1x,
        "baseline": {
            "name": "unit_price_raw_logit_grid",
            "runs": runs,
            **base_1x,
        },
        "scaling": [
            {
                "label": "standard_1x",
                "total_records": sum(len(r) for r in splits_1x.values()),
                "runs": runs,
                "mean_ms": sol_1x["mean_ms"],
                "p50_ms": sol_1x["p50_ms"],
                "p95_ms": sol_1x["p95_ms"],
                "ops_per_sec": sol_1x["ops_per_sec"],
            },
            {
                "label": f"scaled_{scale_factor}x",
                "total_records": sum(len(r) for r in splits_kx.values()),
                "runs": scaled_runs,
                **sol_kx,
            },
        ],
        "quality_metrics": quality,
    }


def _bench_pricing_and_drift(runs: int, seed: int, warmup: int, scale_factor: int) -> dict[str, Any]:
    docs_1x = pricing_and_drift_recalibration.build_devops_lifecycle_traces(seed=seed, scale=1)
    pre_1x = parse(docs_1x["pre_shift"])
    post_1x = parse(docs_1x["post_shift"])
    docs_kx = pricing_and_drift_recalibration.build_devops_lifecycle_traces(seed=seed, scale=scale_factor)
    post_kx = parse(docs_kx["post_shift"])

    pre_profile = profile(pre_1x["profile"])
    deployed_cal = Calibration.from_dict(calibrate(pre_1x["calibration"]).to_dict())
    pre_selection = tune(pre_1x["selection"], deployed_cal, pre_profile, budget=0.0014, min_recall=0.70, min_coverage=0.45)

    def _validate_full_1x(out: dict[str, Any]) -> None:
        if not out.get("feasible") or out["test_metrics"]["count"] != len(post_1x["test"]):
            raise AssertionError("recalibration benchmark returned invalid result")

    def _validate_reprofile_1x(out: dict[str, Any]) -> None:
        if out.get("feasible"):
            if out["test_metrics"]["count"] != len(post_1x["test"]):
                raise AssertionError("reprofile benchmark returned invalid result")
        elif "reason" not in out:
            raise AssertionError("infeasible reprofile benchmark missing reason")

    def _validate_full_kx(out: dict[str, Any]) -> None:
        if not out.get("feasible") or out["test_metrics"]["count"] != len(post_kx["test"]):
            raise AssertionError("scaled recalibration benchmark returned invalid result")

    sol_1x, sol_res = _measure_callable(
        lambda: pricing_and_drift_recalibration.run_full_recalibration_refresh(
            post_1x, budget=0.0014, min_recall=0.70, min_coverage=0.45
        ),
        runs=runs,
        warmup=warmup,
        validator=_validate_full_1x,
        measure_memory=True,
    )
    base_1x, base_res = _measure_callable(
        lambda: pricing_and_drift_recalibration.run_reprofile_only_refresh(
            post_1x, deployed_cal, budget=0.0014, min_recall=0.70, min_coverage=0.45
        ),
        runs=runs,
        warmup=warmup,
        validator=_validate_reprofile_1x,
        measure_memory=True,
    )
    scaled_runs = _scaled_run_count(runs)
    scaled_warmup = min(1, warmup)
    sol_kx, _ = _measure_callable(
        lambda: pricing_and_drift_recalibration.run_full_recalibration_refresh(
            post_kx, budget=0.0014, min_recall=0.70, min_coverage=0.45
        ),
        runs=scaled_runs,
        warmup=scaled_warmup,
        validator=_validate_full_kx,
        measure_memory=False,
    )

    stale_post = pricing_and_drift_recalibration.dispatch_and_score(
        post_1x["test"], deployed_cal, pre_profile, pre_selection["reliability"], pre_selection["abstain"]
    )
    stale_tm = stale_post["test_metrics"]
    full_tm = sol_res["test_metrics"]
    reprofile_tm = base_res["test_metrics"] if base_res.get("feasible") else None
    quality = round_metrics(
        {
            "stale_routing_accuracy": stale_tm["routing_accuracy"],
            "stale_mean_cost_usd": stale_tm["mean_cost"],
            "reprofile_only_feasible": bool(base_res.get("feasible")),
            "reprofile_only_routing_accuracy": reprofile_tm["routing_accuracy"] if reprofile_tm else None,
            "reprofile_only_mean_cost_usd": reprofile_tm["mean_cost"] if reprofile_tm else None,
            "full_recalibration_routing_accuracy": full_tm["routing_accuracy"],
            "full_recalibration_impossible_recall": full_tm["impossible_recall"],
            "routing_accuracy_gain_vs_stale": full_tm["routing_accuracy"] - stale_tm["routing_accuracy"],
            "routing_accuracy_gain_vs_reprofile_only": (
                full_tm["routing_accuracy"] - reprofile_tm["routing_accuracy"] if reprofile_tm else None
            ),
            "impossible_calls_prevented_vs_stale": stale_tm["impossible_calls"] - full_tm["impossible_calls"],
            "recalibrated_mean_cost_usd": full_tm["mean_cost"],
        }
    )

    return {
        "slug": pricing_and_drift_recalibration.SLUG,
        "title": pricing_and_drift_recalibration.TITLE,
        "runs": runs,
        **sol_1x,
        "baseline": {
            "name": "reprofile_only_stale_calibration",
            "runs": runs,
            **base_1x,
        },
        "scaling": [
            {
                "label": "standard_1x",
                "total_records": sum(len(r) for r in post_1x.values()),
                "runs": runs,
                "mean_ms": sol_1x["mean_ms"],
                "p50_ms": sol_1x["p50_ms"],
                "p95_ms": sol_1x["p95_ms"],
                "ops_per_sec": sol_1x["ops_per_sec"],
            },
            {
                "label": f"scaled_{scale_factor}x",
                "total_records": sum(len(r) for r in post_kx.values()),
                "runs": scaled_runs,
                **sol_kx,
            },
        ],
        "quality_metrics": quality,
    }


def _bench_shadow_rollout(runs: int, seed: int, warmup: int, scale_factor: int) -> dict[str, Any]:
    doc_1x = shadow_rollout_regret_audit.build_erp_shadow_traces(seed=seed, scale=1)
    splits_1x = parse(doc_1x)
    doc_kx = shadow_rollout_regret_audit.build_erp_shadow_traces(seed=seed, scale=scale_factor)
    splits_kx = parse(doc_kx)

    def _validate_gate(out: dict[str, Any]) -> None:
        if out["decision"] not in ("PROMOTE", "HOLD") or not out["accounting_conserved"]:
            raise AssertionError("shadow gate benchmark returned invalid result")

    def _validate_baseline(out: dict[str, Any]) -> None:
        if out.get("feasible"):
            if out["decision"] not in ("PROMOTE", "HOLD") or not out["accounting_conserved"]:
                raise AssertionError("baseline shadow gate benchmark returned invalid result")
        elif "reason" not in out:
            raise AssertionError("infeasible baseline shadow gate missing reason")

    sol_1x, sol_res = _measure_callable(
        lambda: shadow_rollout_regret_audit.run_switchcraft_shadow_gate(
            splits_1x,
            budget=0.0015,
            min_recall=0.70,
            min_coverage=0.50,
            incumbent_model=shadow_rollout_regret_audit.DEFAULT_INCUMBENT_MODEL,
        ),
        runs=runs,
        warmup=warmup,
        validator=_validate_gate,
        measure_memory=True,
    )
    base_1x, base_res = _measure_callable(
        lambda: shadow_rollout_regret_audit.run_tuned_raw_logit_shadow_gate(
            splits_1x,
            doc_1x["prices"],
            budget=0.0015,
            min_recall=0.70,
            min_coverage=0.50,
            incumbent_model=shadow_rollout_regret_audit.DEFAULT_INCUMBENT_MODEL,
        ),
        runs=runs,
        warmup=warmup,
        validator=_validate_baseline,
        measure_memory=True,
    )
    scaled_runs = _scaled_run_count(runs)
    scaled_warmup = min(1, warmup)
    sol_kx, _ = _measure_callable(
        lambda: shadow_rollout_regret_audit.run_switchcraft_shadow_gate(
            splits_kx,
            budget=0.0015,
            min_recall=0.70,
            min_coverage=0.50,
            incumbent_model=shadow_rollout_regret_audit.DEFAULT_INCUMBENT_MODEL,
        ),
        runs=scaled_runs,
        warmup=scaled_warmup,
        validator=_validate_gate,
        measure_memory=False,
    )

    ad_tm = sol_res["global_test"]
    base_tm = base_res["test_metrics"] if base_res.get("feasible") else None
    quality = round_metrics(
        {
            "release_decision": sol_res["decision"],
            "baseline_feasible": bool(base_res.get("feasible")),
            "baseline_decision": base_res["decision"],
            "adaptive_routing_accuracy": ad_tm["routing_accuracy"],
            "baseline_routing_accuracy": base_tm["routing_accuracy"] if base_tm else None,
            "routing_accuracy_gain_vs_baseline": (
                ad_tm["routing_accuracy"] - base_tm["routing_accuracy"] if base_tm else None
            ),
            "adaptive_solvable_misses": ad_tm["solvable_misses"],
            "baseline_solvable_misses": base_tm["solvable_misses"] if base_tm else None,
            "adaptive_impossible_calls": ad_tm["impossible_calls"],
            "baseline_impossible_calls": base_tm["impossible_calls"] if base_tm else None,
            "cost_savings_vs_incumbent_pct": sol_res["spend_projection"]["cost_savings_vs_incumbent_pct"],
            "projected_savings_per_100k_usd": sol_res["spend_projection"]["projected_savings_per_100k_usd"],
            "adaptive_mean_correct_regret_usd": ad_tm["mean_correct_regret"],
        }
    )

    return {
        "slug": shadow_rollout_regret_audit.SLUG,
        "title": shadow_rollout_regret_audit.TITLE,
        "runs": runs,
        **sol_1x,
        "baseline": {
            "name": "tuned_raw_logit_shadow_gate",
            "runs": runs,
            **base_1x,
        },
        "scaling": [
            {
                "label": "standard_1x",
                "total_records": sum(len(r) for r in splits_1x.values()),
                "runs": runs,
                "mean_ms": sol_1x["mean_ms"],
                "p50_ms": sol_1x["p50_ms"],
                "p95_ms": sol_1x["p95_ms"],
                "ops_per_sec": sol_1x["ops_per_sec"],
            },
            {
                "label": f"scaled_{scale_factor}x",
                "total_records": sum(len(r) for r in splits_kx.values()),
                "runs": scaled_runs,
                **sol_kx,
            },
        ],
        "quality_metrics": quality,
    }


def run_benchmarks(
    *,
    runs: int = 6,
    seed: int = 42,
    warmup: int = 1,
    scale_factor: int = 2,
) -> dict[str, Any]:
    """Execute all offline benchmarks with strict parameter validation."""
    runs = require_int(runs, "runs", minimum=1, maximum=200)
    seed = require_int(seed, "seed")
    warmup = require_int(warmup, "warmup", minimum=0, maximum=20)
    scale_factor = require_int(scale_factor, "scale_factor", minimum=2, maximum=10)

    benchmarks = [
        _bench_budget_frontier(runs, seed, warmup, scale_factor),
        _bench_pricing_and_drift(runs, seed, warmup, scale_factor),
        _bench_shadow_rollout(runs, seed, warmup, scale_factor),
    ]
    return copy.deepcopy(
        {
            "environment": {
                "python": platform.python_version(),
                "platform": sys.platform,
                "seed": seed,
                "runs": runs,
                "warmup": warmup,
                "scale_factor": scale_factor,
                "setup_excluded_from_timing": True,
                "tracemalloc_isolated": True,
                "gc_collected_before_tracemalloc": True,
            },
            "benchmarks": benchmarks,
        }
    )


def render_text(payload: dict[str, Any]) -> str:
    """Render an ASCII-safe benchmark summary table with aligned primary and baseline columns."""
    env = payload["environment"]
    label_width = max(
        36,
        *(len(entry["slug"]) for entry in payload["benchmarks"]),
        *(len(f"  baseline: {entry['baseline']['name']}") for entry in payload["benchmarks"]),
    )
    total_width = label_width + 52
    lines = [
        f"Offline Tool-Routing Use-Case Benchmarks (runs={env['runs']}, seed={env['seed']}, scale={env['scale_factor']}x)",
        "=" * total_width,
        f"{'Use Case':<{label_width}} {'Mean(ms)':>9} {'P50(ms)':>9} {'P95(ms)':>9} {'Ops/s':>9} {'PeakKB':>9}",
        "-" * total_width,
    ]
    for entry in payload["benchmarks"]:
        lines.append(
            f"{entry['slug']:<{label_width}} {entry['mean_ms']:9.2f} {entry['p50_ms']:9.2f} "
            f"{entry['p95_ms']:9.2f} {entry['ops_per_sec']:9.2f} {entry['peak_memory_kb']:9.2f}"
        )
        base = entry["baseline"]
        base_label = f"  baseline: {base['name']}"
        lines.append(
            f"{base_label:<{label_width}} {base['mean_ms']:9.2f} {base['p50_ms']:9.2f} "
            f"{base['p95_ms']:9.2f} {base['ops_per_sec']:9.2f} {base['peak_memory_kb']:9.2f}"
        )
        scaled = entry["scaling"][-1]
        lines.append(
            f"  scaling ({scaled['label']}, n={scaled['total_records']}, runs={scaled['runs']}): "
            f"mean={scaled['mean_ms']:.2f}ms p50={scaled['p50_ms']:.2f}ms p95={scaled['p95_ms']:.2f}ms"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run offline benchmarks for practical tool-routing use cases.")
    parser.add_argument("--runs", type=int, default=6, help="Timed iterations per benchmark (default: 6)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup iterations before timing (default: 1)")
    parser.add_argument("--scale-factor", type=int, default=2, help="Scale multiplier for large workload (default: 2)")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args(argv)
    try:
        payload = run_benchmarks(
            runs=args.runs,
            seed=args.seed,
            warmup=args.warmup,
            scale_factor=args.scale_factor,
        )
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(render_text(payload))


if __name__ == "__main__":
    main()
