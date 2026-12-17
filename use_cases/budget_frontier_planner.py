"""Use Case 1: Multi-tier support-desk SLA and cost-budget Pareto frontier planner.

Exercises `routing.data.parse`, `routing.policy.profile`, `routing.calibrate.calibrate`,
`routing.policy.tune`, `routing.policy.route`, and `routing.metrics.evaluate` to plan
feasible operating points across a ladder of per-request USD budgets and compare
Switchcraft against both fixed models and a symmetric unit-price raw-logit heuristic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import copy
from itertools import product
from math import fsum
import random
from typing import Any

from routing.calibrate import Calibration, calibrate, sigmoid
from routing.data import Row, parse
from routing.metrics import evaluate
from routing.policy import profile, route, tune

from ._common import (
    advertised_unit_rates,
    clone_decision,
    evaluate_choices_copy,
    materialize_sequence,
    parse_trace_document,
    require_finite_float,
    require_int,
    require_nonempty_splits,
    round_metrics,
    unit_price_raw_logit_choice,
)

SLUG = "budget_frontier_planner"
TITLE = "Multi-Tier Support Budget & SLA Pareto Frontier Planner"
SUMMARY = (
    "Sweeps per-request USD budget tiers under abstention and coverage SLAs across four "
    "support-desk models, exposing low-unit-rate verbosity traps and extracting the Pareto frontier."
)

DEFAULT_BUDGETS: tuple[float, ...] = (0.00005, 0.00028, 0.00060, 0.00110, 0.00220)

_SUPPORT_PRICES: dict[str, list[float]] = {
    "nano_fast": [0.60, 2.40],
    "budget_verbose": [0.45, 1.80],
    "mid_concise": [1.20, 4.00],
    "frontier_specialist": [6.50, 18.00],
}

_BASE_TOKENS: dict[str, tuple[int, int]] = {
    "nano_fast": (120, 55),
    "budget_verbose": (120, 560),
    "mid_concise": (120, 85),
    "frontier_specialist": (120, 110),
}

_SPLIT_GROUP_MULTIPLIERS: tuple[tuple[str, int], ...] = (
    ("profile", 4),
    ("calibration", 6),
    ("selection", 4),
    ("test", 8),
)

_ARCHETYPES: tuple[str, ...] = (
    "easy_lookup",
    "medium_billing",
    "policy_synthesis",
    "hard_dispute",
    "ambiguous_unanswerable",
)

_ARCHETYPE_PROMPTS: dict[str, tuple[str, ...]] = {
    "easy_lookup": (
        "Check shipment carrier status for order",
        "Fetch billing cycle renewal date for account",
        "Look up active seat count for workspace",
        "Verify primary support contact email for tenant",
    ),
    "medium_billing": (
        "Calculate prorated mid-cycle upgrade credit for invoice",
        "Reconcile duplicate tax withholding line item on ledger",
        "Apply contractual volume discount schedule to quote",
        "Audit regional VAT exemption certificate for subsidiary",
    ),
    "policy_synthesis": (
        "Cross-check multi-region warranty return clause for order",
        "Compile bundled license downgrade entitlement rules for tenant",
        "Evaluate tiered partner rebate eligibility across quarters for account",
        "Verify phased enterprise seat migration schedule for contract",
    ),
    "hard_dispute": (
        "Trace cross-currency chargeback reversal across linked ledgers for case",
        "Resolve multi-entity enterprise SLA penalty credit calculation for ticket",
        "Reconstruct split-payment refund cascade after partial return on order",
        "Arbitrate conflicting contract amendment and renewal cap for account",
    ),
    "ambiguous_unanswerable": (
        "Handle that billing thing from last week for reference",
        "Undo whatever changed on our account yesterday for reference",
        "Fix the broken number they emailed about for reference",
        "Approve the special exception we discussed earlier for reference",
    ),
}


def build_support_desk_traces(seed: int = 42, scale: int = 1) -> dict[str, Any]:
    """Generate deterministic multi-tier customer-support tool-routing traces.

    Includes four candidate models across five difficulty archetypes where `budget_verbose`
    has the lowest advertised per-million token rate yet higher per-request cost than
    `nano_fast` and `mid_concise` due to verbose output tokens, plus positive raw-logit
    overconfidence bias on failing requests.
    """
    seed = require_int(seed, "seed")
    scale = require_int(scale, "scale", minimum=1, maximum=25)
    rng = random.Random(seed)

    records: list[dict[str, Any]] = []
    global_idx = 0

    for split_name, base_per_archetype in _SPLIT_GROUP_MULTIPLIERS:
        per_archetype = base_per_archetype * scale
        for idx in range(per_archetype):
            for arch in _ARCHETYPES:
                global_idx += 1
                templates = _ARCHETYPE_PROMPTS[arch]
                template = templates[(idx + global_idx) % len(templates)]
                dataset = "billing_crm" if arch in ("medium_billing", "hard_dispute") else "order_support"
                req_id = f"{split_name[0]}{global_idx:04d}"
                request_text = f"{template} SUP-{split_name.upper()[:3]}-{global_idx:04d}"

                if arch == "easy_lookup":
                    means = {"nano_fast": 3.2, "budget_verbose": 4.2, "mid_concise": 3.0, "frontier_specialist": 3.4}
                    labels = {"nano_fast": 1, "budget_verbose": 1, "mid_concise": 1, "frontier_specialist": 1}
                elif arch == "medium_billing":
                    means = {"nano_fast": -2.7, "budget_verbose": 4.0, "mid_concise": 3.1, "frontier_specialist": 3.2}
                    labels = {"nano_fast": 0, "budget_verbose": 1, "mid_concise": 1, "frontier_specialist": 1}
                elif arch == "policy_synthesis":
                    means = {"nano_fast": -2.8, "budget_verbose": 4.1, "mid_concise": -2.4, "frontier_specialist": 3.3}
                    labels = {"nano_fast": 0, "budget_verbose": 1, "mid_concise": 0, "frontier_specialist": 1}
                elif arch == "hard_dispute":
                    means = {"nano_fast": -2.9, "budget_verbose": 1.35, "mid_concise": -2.5, "frontier_specialist": 3.4}
                    labels = {"nano_fast": 0, "budget_verbose": 0, "mid_concise": 0, "frontier_specialist": 1}
                else:
                    means = {"nano_fast": -2.9, "budget_verbose": 1.25, "mid_concise": -2.6, "frontier_specialist": -2.7}
                    labels = {"nano_fast": 0, "budget_verbose": 0, "mid_concise": 0, "frontier_specialist": 0}

                # Inject occasional realistic miscalibration noise on held-out / tuning splits.
                if split_name != "profile" and idx == per_archetype - 1 and arch == "hard_dispute":
                    means["mid_concise"] = 1.9

                models_payload: dict[str, list[Any]] = {}
                for model_name in sorted(_SUPPORT_PRICES):
                    base_in, base_out = _BASE_TOKENS[model_name]
                    in_tok = max(20, int(round(base_in * rng.uniform(0.90, 1.12))))
                    out_tok = max(15, int(round(base_out * rng.uniform(0.90, 1.12))))
                    # Occasional verbose spike on a test lookup for realistic non-zero hindsight regret.
                    if split_name == "test" and idx == per_archetype - 1 and arch == "easy_lookup" and model_name == "nano_fast":
                        out_tok = 440
                    logit = round(rng.gauss(means[model_name], 0.35), 4)
                    models_payload[model_name] = [logit, in_tok, out_tok, labels[model_name]]

                records.append(
                    {
                        "id": req_id,
                        "dataset": dataset,
                        "split": split_name,
                        "request": request_text,
                        "models": models_payload,
                    }
                )

    return {
        "prices": {k: list(v) for k, v in sorted(_SUPPORT_PRICES.items())},
        "records": records,
    }


def detect_verbosity_rank_inversions(
    prices: dict[str, list[float | int]],
    profiled_costs: dict[str, float],
) -> list[dict[str, Any]]:
    """Find model pairs where lower advertised $/1M rate hides higher profiled per-request cost."""
    unit_rates = advertised_unit_rates(prices)
    names = sorted(prices)
    inversions: list[dict[str, Any]] = []
    for i, m_low_rate in enumerate(names):
        for m_high_rate in names[i + 1 :]:
            pair_a, pair_b = (
                (m_low_rate, m_high_rate)
                if unit_rates[m_low_rate] <= unit_rates[m_high_rate]
                else (m_high_rate, m_low_rate)
            )
            if unit_rates[pair_a] < unit_rates[pair_b] and profiled_costs[pair_a] > profiled_costs[pair_b]:
                inversions.append(
                    {
                        "cheaper_unit_rate_model": pair_a,
                        "cheaper_profiled_model": pair_b,
                        "unit_rate_ratio": round(unit_rates[pair_b] / max(unit_rates[pair_a], 1e-12), 4),
                        "profiled_cost_ratio": round(profiled_costs[pair_a] / max(profiled_costs[pair_b], 1e-12), 4),
                    }
                )
    inversions.sort(key=lambda item: (item["cheaper_unit_rate_model"], item["cheaper_profiled_model"]))
    return inversions


def _validate_budgets(budgets: Any, *, sort_values: bool = True) -> list[float]:
    if budgets is None:
        return list(DEFAULT_BUDGETS)
    raw = materialize_sequence(budgets, "budgets")
    validated: list[float] = []
    seen: set[float] = set()
    for idx, val in enumerate(raw):
        num = require_finite_float(val, f"budgets[{idx}]", minimum=0.0)
        if num in seen:
            raise ValueError(f"duplicate budget value {num}")
        seen.add(num)
        validated.append(num)
    return sorted(validated) if sort_values else validated


def extract_pareto_frontier(feasible_points: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract non-dominated (minimize mean_cost, maximize routing_accuracy, decisive_accuracy) tiers."""
    if isinstance(feasible_points, (str, bytes, bytearray, Mapping)) or not isinstance(feasible_points, Iterable):
        raise ValueError("feasible_points must be an iterable of tier dicts")
    points = list(feasible_points)
    frontier: list[dict[str, Any]] = []
    for idx, candidate in enumerate(points):
        c_cost = candidate["test_metrics"]["mean_cost"]
        c_route = candidate["test_metrics"]["routing_accuracy"]
        c_dec = candidate["test_metrics"]["decisive_accuracy"]
        c_dec_val = -1.0 if c_dec is None else c_dec
        dominated = False
        for jdx, other in enumerate(points):
            if idx == jdx:
                continue
            o_cost = other["test_metrics"]["mean_cost"]
            o_route = other["test_metrics"]["routing_accuracy"]
            o_dec = other["test_metrics"]["decisive_accuracy"]
            o_dec_val = -1.0 if o_dec is None else o_dec
            if o_cost <= c_cost and o_route >= c_route and o_dec_val >= c_dec_val:
                strictly_better = (o_cost < c_cost) or (o_route > c_route) or (o_dec_val > c_dec_val)
                equal_tie = o_cost == c_cost and o_route == c_route and o_dec_val == c_dec_val
                o_budget = other["budget"]
                c_budget = candidate["budget"]
                if strictly_better or (equal_tie and (o_budget < c_budget or (o_budget == c_budget and jdx < idx))):
                    dominated = True
                    break
        if not dominated:
            frontier.append(copy.deepcopy(candidate))
    frontier.sort(key=lambda item: (item["test_metrics"]["mean_cost"], item["budget"]))
    return frontier


def run_unit_price_heuristic_frontier(
    splits: dict[str, list[Row]],
    prices: dict[str, list[float | int]],
    budgets: Iterable[float],
    *,
    min_recall: float = 0.70,
    min_coverage: float = 0.40,
) -> dict[str, Any]:
    """Fair symmetric baseline: searches a 441-point raw-logit grid ordered by advertised $/1M rate.

    Skips token-volume profiling, Platt calibration, and learned multivariate joint-failure
    abstention, while still receiving exact selection-split cost feedback during its grid search.
    """
    require_nonempty_splits(splits, ("selection", "test"))
    budget_list = _validate_budgets(budgets, sort_values=False)
    min_recall = require_finite_float(min_recall, "min_recall", minimum=0.0, maximum=1.0)
    min_coverage = require_finite_float(min_coverage, "min_coverage", minimum=0.0, maximum=1.0)
    unit_rates = advertised_unit_rates(prices)
    sel_rows = splits["selection"]
    test_rows = splits["test"]
    if not any(r.decisive for r in sel_rows) or not any(r.impossible for r in sel_rows):
        raise ValueError("selection needs both decisive and impossible requests")
    raw_sel = [{m: sigmoid(r.logits[m]) for m in sorted(r.logits)} for r in sel_rows]
    raw_max_sel = [max(probs.values()) for probs in raw_sel]

    grid_cache: list[tuple[float, float, float, float, float, float, float, float]] = []
    for a, b in product(range(21), repeat=2):
        conf = a / 20.0
        abstain_floor = b / 20.0
        sel_choices: list[str | None] = []
        for probs, max_p in zip(raw_sel, raw_max_sel):
            if max_p < abstain_floor:
                sel_choices.append(None)
                continue
            eligible = [m for m, val in probs.items() if val >= conf]
            if eligible:
                sel_choices.append(min(eligible, key=lambda m: (unit_rates[m], -probs[m], m)))
            else:
                sel_choices.append(min(probs, key=lambda m: (-probs[m], unit_rates[m], m)))
        sel_metrics, _ = evaluate(sel_rows, sel_choices)
        grid_cache.append(
            (
                conf,
                abstain_floor,
                float(sel_metrics["mean_cost"]),
                float(sel_metrics["impossible_recall"] or 0.0),
                float(sel_metrics["coverage"] or 0.0),
                float(sel_metrics["decisive_accuracy"] or 0.0),
                float(sel_metrics["routing_accuracy"] or 0.0),
                float(sel_metrics["answer_accuracy"] or 0.0),
            )
        )

    tiers: list[dict[str, Any]] = []
    for budget in budget_list:
        best_key = None
        best_pair: tuple[float, float, float] | None = None
        for conf, abstain_floor, sel_cost, imp_rec, cov, dec_acc, route_acc, ans_acc in grid_cache:
            if sel_cost > budget:
                continue
            if imp_rec < min_recall or cov < min_coverage:
                continue
            key = (dec_acc, route_acc, ans_acc, -sel_cost)
            if best_key is None or key > best_key:
                best_key = key
                best_pair = (conf, abstain_floor, sel_cost)
        if best_pair is None:
            tiers.append({"budget": budget, "feasible": False, "reason": "no feasible raw-logit threshold pair"})
            continue
        conf, abstain_floor, sel_cost = best_pair
        test_choices = [
            unit_price_raw_logit_choice(row, unit_rates, conf, abstain_floor)[0]
            for row in test_rows
        ]
        test_metrics, _ = evaluate_choices_copy(test_rows, test_choices)
        tiers.append(
            {
                "budget": budget,
                "feasible": True,
                "confidence_threshold": conf,
                "abstain_floor": abstain_floor,
                "selection_mean_cost": sel_cost,
                "test_metrics": test_metrics,
            }
        )

    feasible = [t for t in tiers if t["feasible"]]
    return {
        "name": "unit_price_raw_logit_grid",
        "feasible_count": len(feasible),
        "infeasible_count": len(tiers) - len(feasible),
        "tiers": tiers,
    }


def run_switchcraft_frontier(
    splits: dict[str, list[Row]],
    prices: dict[str, list[float | int]],
    budgets: Iterable[float],
    *,
    min_recall: float = 0.70,
    min_coverage: float = 0.40,
) -> dict[str, Any]:
    """Execute the core Switchcraft profile + calibrate + multi-budget tune + test evaluation."""
    require_nonempty_splits(splits)
    min_recall = require_finite_float(min_recall, "min_recall", minimum=0.0, maximum=1.0)
    min_coverage = require_finite_float(min_coverage, "min_coverage", minimum=0.0, maximum=1.0)
    validated_budgets = _validate_budgets(budgets, sort_values=False)
    profiled_costs = profile(splits["profile"])
    cal: Calibration = calibrate(splits["calibration"])
    sel_rows = splits["selection"]
    if not any(r.decisive for r in sel_rows) or not any(r.impossible for r in sel_rows):
        raise ValueError("selection needs both decisive and impossible requests")
    test_rows = splits["test"]
    test_predictions = [cal.predict(row.logits) for row in test_rows]

    tiers: list[dict[str, Any]] = []
    for budget in validated_budgets:
        try:
            selected = tune(
                sel_rows,
                cal,
                profiled_costs,
                budget=budget,
                min_recall=min_recall,
                min_coverage=min_coverage,
            )
        except ValueError as exc:
            if str(exc) != "no feasible threshold pair":
                raise
            tiers.append(
                {
                    "budget": budget,
                    "feasible": False,
                    "reason": str(exc),
                }
            )
            continue

        decisions = [
            route(dict(probs), no_sol, profiled_costs, selected["reliability"], selected["abstain"])
            for probs, no_sol in test_predictions
        ]
        test_metrics, audit_rows = evaluate_choices_copy(test_rows, (d.model for d in decisions))
        model_distribution: dict[str, int] = {"abstain": 0}
        for model_name in sorted(profiled_costs):
            model_distribution[model_name] = 0
        for dec in decisions:
            key = "abstain" if dec.model is None else dec.model
            model_distribution[key] = model_distribution.get(key, 0) + 1

        tiers.append(
            {
                "budget": budget,
                "feasible": True,
                "reliability": selected["reliability"],
                "abstain": selected["abstain"],
                "selection_mean_profiled_cost": selected["mean_profiled_cost"],
                "selection_metrics": copy.deepcopy(selected["metrics"]),
                "test_metrics": test_metrics,
                "dispatch_counts": model_distribution,
                "sample_decisions": [clone_decision(d) for d in decisions[:4]],
                "audit_count": len(audit_rows),
            }
        )

    feasible_tiers = [t for t in tiers if t["feasible"]]
    pareto_frontier = extract_pareto_frontier(feasible_tiers)
    inversions = detect_verbosity_rank_inversions(prices, profiled_costs)
    best_adaptive = (
        max(
            feasible_tiers,
            key=lambda t: (
                t["test_metrics"]["routing_accuracy"],
                t["test_metrics"]["decisive_accuracy"] if t["test_metrics"]["decisive_accuracy"] is not None else -1.0,
                -t["test_metrics"]["mean_cost"],
                -t["budget"],
            ),
        )
        if feasible_tiers
        else None
    )
    return {
        "profiled_costs": copy.deepcopy(profiled_costs),
        "advertised_unit_rates": advertised_unit_rates(prices),
        "verbosity_rank_inversions": inversions,
        "calibration": cal.to_dict(),
        "tiers": tiers,
        "pareto_frontier": pareto_frontier,
        "best_operating_point": copy.deepcopy(best_adaptive),
    }


def run_frontier_analysis(
    splits: dict[str, list[Row]],
    prices: dict[str, list[float | int]],
    budgets: Iterable[float],
    *,
    min_recall: float = 0.70,
    min_coverage: float = 0.40,
) -> dict[str, Any]:
    """Run Switchcraft frontier planning alongside fixed-model and symmetric unit-price baselines."""
    require_nonempty_splits(splits)
    budget_list = _validate_budgets(budgets, sort_values=False)
    min_recall = require_finite_float(min_recall, "min_recall", minimum=0.0, maximum=1.0)
    min_coverage = require_finite_float(min_coverage, "min_coverage", minimum=0.0, maximum=1.0)
    core = run_switchcraft_frontier(
        splits,
        prices,
        budget_list,
        min_recall=min_recall,
        min_coverage=min_coverage,
    )
    profiled_costs = core["profiled_costs"]
    test_rows = splits["test"]
    feasible_tiers = [t for t in core["tiers"] if t["feasible"]]

    fixed_models = {
        name: evaluate_choices_copy(test_rows, [name] * len(test_rows))[0]
        for name in sorted(profiled_costs)
    }
    baseline = run_unit_price_heuristic_frontier(
        splits,
        prices,
        budget_list,
        min_recall=min_recall,
        min_coverage=min_coverage,
    )

    baseline_by_budget = {t["budget"]: t for t in baseline["tiers"] if t["feasible"]}
    matched_comparisons: list[dict[str, Any]] = []
    for tier in feasible_tiers:
        b = tier["budget"]
        if b in baseline_by_budget:
            base_tm = baseline_by_budget[b]["test_metrics"]
            ad_tm = tier["test_metrics"]
            cost_saving_pct = (
                (1.0 - ad_tm["mean_cost"] / base_tm["mean_cost"]) * 100.0
                if (base_tm["mean_cost"] and base_tm["mean_cost"] > 0)
                else 0.0
            )
            matched_comparisons.append(
                {
                    "budget": b,
                    "adaptive_routing_accuracy": ad_tm["routing_accuracy"],
                    "baseline_routing_accuracy": base_tm["routing_accuracy"],
                    "routing_accuracy_gain": ad_tm["routing_accuracy"] - base_tm["routing_accuracy"],
                    "adaptive_mean_cost": ad_tm["mean_cost"],
                    "baseline_mean_cost": base_tm["mean_cost"],
                    "cost_savings_vs_baseline_pct": cost_saving_pct,
                }
            )

    mean_routing_gain = (
        fsum(c["routing_accuracy_gain"] for c in matched_comparisons) / len(matched_comparisons)
        if matched_comparisons
        else None
    )
    mean_cost_savings_vs_baseline_pct = (
        fsum(c["cost_savings_vs_baseline_pct"] for c in matched_comparisons) / len(matched_comparisons)
        if matched_comparisons
        else None
    )

    return {
        **core,
        "fixed_models": fixed_models,
        "baseline": baseline,
        "matched_comparisons": matched_comparisons,
        "mean_routing_accuracy_gain_vs_baseline": mean_routing_gain,
        "mean_cost_savings_vs_baseline_pct": mean_cost_savings_vs_baseline_pct,
    }


def run_use_case(
    *,
    seed: int = 42,
    scale: int = 1,
    budgets: Any = None,
    min_recall: float = 0.70,
    min_coverage: float = 0.40,
    trace_document: Any = None,
) -> dict[str, Any]:
    """Run Use Case 1 end-to-end with strict validation and defensive isolation."""
    seed = require_int(seed, "seed")
    scale = require_int(scale, "scale", minimum=1, maximum=25)
    budget_list = _validate_budgets(budgets)
    min_recall = require_finite_float(min_recall, "min_recall", minimum=0.0, maximum=1.0)
    min_coverage = require_finite_float(min_coverage, "min_coverage", minimum=0.0, maximum=1.0)

    if trace_document is None:
        doc = build_support_desk_traces(seed=seed, scale=scale)
        splits = parse(doc)
    else:
        doc, splits = parse_trace_document(trace_document, name="trace_document")

    analysis = run_frontier_analysis(
        splits,
        doc["prices"],
        budget_list,
        min_recall=min_recall,
        min_coverage=min_coverage,
    )

    feasible_count = sum(1 for t in analysis["tiers"] if t["feasible"])
    infeasible_count = len(analysis["tiers"]) - feasible_count
    best = analysis["best_operating_point"]
    expensive_fixed_name = max(analysis["profiled_costs"], key=lambda m: (analysis["profiled_costs"][m], m))
    expensive_fixed_cost = analysis["fixed_models"][expensive_fixed_name]["mean_cost"]

    best_cost = best["test_metrics"]["mean_cost"] if best else None
    cost_savings_vs_specialist_pct = (
        (1.0 - best_cost / expensive_fixed_cost) * 100.0
        if (best_cost is not None and expensive_fixed_cost and expensive_fixed_cost > 0)
        else None
    )

    metrics = round_metrics(
        {
            "total_records": sum(len(rows) for rows in splits.values()),
            "budget_tiers_evaluated": len(budget_list),
            "feasible_tiers": feasible_count,
            "infeasible_tiers": infeasible_count,
            "pareto_points": len(analysis["pareto_frontier"]),
            "verbosity_rank_inversions": len(analysis["verbosity_rank_inversions"]),
            "best_routing_accuracy": best["test_metrics"]["routing_accuracy"] if best else None,
            "best_decisive_accuracy": best["test_metrics"]["decisive_accuracy"] if best else None,
            "best_impossible_recall": best["test_metrics"]["impossible_recall"] if best else None,
            "best_mean_cost_usd": best_cost,
            "cost_savings_vs_priciest_fixed_pct": cost_savings_vs_specialist_pct,
            "baseline_feasible_tiers": analysis["baseline"]["feasible_count"],
            "mean_routing_accuracy_gain_vs_baseline": analysis["mean_routing_accuracy_gain_vs_baseline"],
            "mean_cost_savings_vs_baseline_pct": analysis["mean_cost_savings_vs_baseline_pct"],
        }
    )

    return copy.deepcopy(
        {
            "slug": SLUG,
            "title": TITLE,
            "summary": SUMMARY,
            "metrics": metrics,
            "result": round_metrics(analysis),
        }
    )
