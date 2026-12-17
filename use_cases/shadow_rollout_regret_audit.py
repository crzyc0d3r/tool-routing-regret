"""Use Case 3: Multi-domain shadow-rollout release gate and hindsight regret audit.

Exercises `routing.data.parse`, `routing.policy.experiment`, `routing.calibrate.Calibration`,
`routing.policy.route`, and `routing.metrics.evaluate` to audit a shadow-mode Switchcraft
router across three enterprise ERP tool domains (`inventory_sql`, `approval_workflow`,
`compliance_check`). Decomposes true hindsight regret on correct answers from misses,
verifies per-domain slice safety, compares apples-to-apples against both the fixed incumbent
model and a fair selection-tuned raw-logit shadow-gate baseline, and emits a Go/No-Go verdict.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
from itertools import product
from math import fsum
import random
from typing import Any

from routing.calibrate import Calibration, sigmoid
from routing.data import Row, parse
from routing.metrics import evaluate
from routing.policy import experiment, route

from ._common import (
    advertised_unit_rates,
    evaluate_choices_copy,
    parse_trace_document,
    require_finite_float,
    require_int,
    require_nonempty_splits,
    require_nonempty_str,
    round_metrics,
    unit_price_raw_logit_choice,
)

SLUG = "shadow_rollout_regret_audit"
TITLE = "Multi-Domain Shadow-Rollout Release Gate & Regret Audit"
SUMMARY = (
    "Audits shadow-mode routing across three ERP tool domains with per-slice safety checks, "
    "hindsight regret decomposition, 100k-request spend projection, and a fair tuned raw-logit comparison."
)

DEFAULT_INCUMBENT_MODEL = "frontier_erp"

DEFAULT_GATE_POLICY: dict[str, float] = {
    "min_routing_accuracy": 0.85,
    "max_solvable_miss_rate": 0.15,
    "max_impossible_call_rate": 0.25,
    "min_cost_savings_pct": 25.0,
    "min_worst_domain_routing_accuracy": 0.75,
}

_ERP_PRICES: dict[str, list[float]] = {
    "mini_erp": [0.60, 2.20],
    "mid_erp": [1.80, 5.50],
    "frontier_erp": [7.50, 22.00],
}

_ERP_TOKENS: dict[str, tuple[int, int]] = {
    "mini_erp": (110, 55),
    "mid_erp": (110, 105),
    "frontier_erp": (110, 130),
}

_DOMAIN_SCHEDULES: dict[str, tuple[str, ...]] = {
    "inventory_sql": (
        "easy", "easy", "easy", "easy", "easy",
        "medium", "medium", "medium",
        "hard", "hard",
        "impossible", "impossible",
    ),
    "approval_workflow": (
        "easy", "easy",
        "medium", "medium", "medium", "medium",
        "hard", "hard", "hard",
        "impossible", "impossible", "impossible",
    ),
    "compliance_check": (
        "easy", "easy",
        "medium", "medium",
        "hard", "hard", "hard", "hard",
        "impossible", "impossible", "impossible", "impossible",
    ),
}

_SPLIT_REPEATS: tuple[tuple[str, int], ...] = (
    ("profile", 1),
    ("calibration", 1),
    ("selection", 1),
    ("test", 1),
)

_DOMAIN_PROMPTS: dict[str, tuple[str, ...]] = {
    "inventory_sql": (
        "Query warehouse bin stock level for SKU",
        "Sum inbound purchase receipts across depots for part",
        "Check safety-stock reorder threshold for catalog item",
        "List backordered stock transfers for facility",
    ),
    "approval_workflow": (
        "Verify departmental spend limit sign-off chain for requisition",
        "Route capital expenditure exception to regional controller for PO",
        "Validate dual-signature vendor onboarding approval for contract",
        "Reconcile delegated budget authority override for request",
    ),
    "compliance_check": (
        "Screen cross-border supplier sanctions registry for entity",
        "Verify SOX segregation-of-duties conflict matrix for journal",
        "Check export-control classification schedule for shipment",
        "Audit statutory retention policy exception for filing",
    ),
}


def build_erp_shadow_traces(seed: int = 42, scale: int = 1) -> dict[str, Any]:
    """Generate deterministic multi-domain ERP shadow-traffic traces.

    Models heterogeneous per-model logit calibration: `mini_erp` is positively biased on
    failing queries (+1.5..+1.7 raw logits), while `mid_erp` is negatively biased (-0.30 on
    solvable medium queries vs -3.6 on failing queries). A single global raw-logit threshold
    cannot simultaneously filter `mini_erp` overconfidence and retain `mid_erp` medium calls
    within budget, whereas per-model Platt calibration and the joint-failure abstention head
    separate all tiers cleanly.
    """
    seed = require_int(seed, "seed")
    scale = require_int(scale, "scale", minimum=1, maximum=25)
    rng = random.Random(seed)

    records: list[dict[str, Any]] = []
    global_idx = 0

    for split_name, base_repeats in _SPLIT_REPEATS:
        repeats = base_repeats * scale
        for domain in sorted(_DOMAIN_SCHEDULES):
            schedule = _DOMAIN_SCHEDULES[domain]
            templates = _DOMAIN_PROMPTS[domain]
            for rep in range(repeats):
                for pos, arch in enumerate(schedule):
                    global_idx += 1
                    req_id = f"{split_name[0]}{global_idx:04d}"
                    template = templates[(rep + pos) % len(templates)]
                    if arch == "impossible":
                        request_text = (
                            f"Process unspecified {domain.replace('_', ' ')} item "
                            f"ERP-{split_name.upper()[:3]}-{global_idx:04d}"
                        )
                    else:
                        request_text = f"{template} ERP-{split_name.upper()[:3]}-{global_idx:04d}"

                    if arch == "easy":
                        means = {"mini_erp": 4.3, "mid_erp": -0.25, "frontier_erp": 3.4}
                        labels = {"mini_erp": 1, "mid_erp": 1, "frontier_erp": 1}
                    elif arch == "medium":
                        means = {"mini_erp": 1.7, "mid_erp": -0.30, "frontier_erp": 3.3}
                        labels = {"mini_erp": 0, "mid_erp": 1, "frontier_erp": 1}
                    elif arch == "hard":
                        means = {"mini_erp": 1.6, "mid_erp": -3.6, "frontier_erp": 3.5}
                        labels = {"mini_erp": 0, "mid_erp": 0, "frontier_erp": 1}
                    else:
                        means = {"mini_erp": 1.5, "mid_erp": -3.7, "frontier_erp": -2.7}
                        labels = {"mini_erp": 0, "mid_erp": 0, "frontier_erp": 0}

                    # Realistic occasional verbose spike and one borderline compliance_check observation on test.
                    spike_mini = split_name == "test" and rep == 0 and pos == 0 and domain == "inventory_sql"
                    if split_name == "test" and rep == 0 and domain == "compliance_check" and arch == "hard" and pos == 4:
                        means["mid_erp"] = -0.15

                    models_payload: dict[str, list[Any]] = {}
                    for model_name in sorted(_ERP_PRICES):
                        base_in, base_out = _ERP_TOKENS[model_name]
                        in_tok = max(20, int(round(base_in * rng.uniform(0.90, 1.12))))
                        out_tok = max(15, int(round(base_out * rng.uniform(0.90, 1.12))))
                        if spike_mini and model_name == "mini_erp":
                            out_tok = 460
                        logit = round(rng.gauss(means[model_name], 0.35), 4)
                        models_payload[model_name] = [logit, in_tok, out_tok, labels[model_name]]

                    records.append(
                        {
                            "id": req_id,
                            "dataset": domain,
                            "split": split_name,
                            "request": request_text,
                            "models": models_payload,
                        }
                    )

    return {
        "prices": {k: list(v) for k, v in sorted(_ERP_PRICES.items())},
        "records": records,
    }


def _validate_gate_policy(gate_policy: Any) -> dict[str, float]:
    policy = dict(DEFAULT_GATE_POLICY)
    if gate_policy is None:
        return policy
    if not isinstance(gate_policy, Mapping):
        raise ValueError("gate_policy must be a mapping")
    non_str_keys = [k for k in gate_policy if not isinstance(k, str)]
    if non_str_keys:
        raise ValueError(f"gate_policy keys must be strings; got {sorted(non_str_keys, key=repr)}")
    unknown = sorted(set(gate_policy) - set(DEFAULT_GATE_POLICY))
    if unknown:
        raise ValueError(f"unknown gate_policy keys: {unknown}")
    for key, val in gate_policy.items():
        if key == "min_cost_savings_pct":
            policy[key] = require_finite_float(val, f"gate_policy[{key!r}]", minimum=-100.0, maximum=100.0)
        else:
            policy[key] = require_finite_float(val, f"gate_policy[{key!r}]", minimum=0.0, maximum=1.0)
    return policy


def _evaluate_shadow_gate_core(
    test_rows: list[Row],
    chosen_models: list[str | None],
    incumbent: str,
    policy: dict[str, float],
    *,
    global_summary: dict[str, Any] | None = None,
    global_audit: list[dict[str, Any]] | None = None,
    incumbent_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Shared per-domain slice audit, regret decomposition, and 5-check release gate."""
    if not test_rows:
        raise ValueError("test split must not be empty")
    if global_summary is None or global_audit is None:
        adaptive_tm, audit_rows = evaluate_choices_copy(test_rows, chosen_models)
    else:
        adaptive_tm = copy.deepcopy(global_summary)
        audit_rows = copy.deepcopy(global_audit)

    if incumbent_summary is None:
        incumbent_tm, _ = evaluate_choices_copy(test_rows, [incumbent] * len(test_rows))
    else:
        incumbent_tm = copy.deepcopy(incumbent_summary)

    grouped_rows: dict[str, list[Row]] = {}
    grouped_choices: dict[str, list[str | None]] = {}
    for row, chosen in zip(test_rows, chosen_models, strict=True):
        grouped_rows.setdefault(row.dataset, []).append(row)
        grouped_choices.setdefault(row.dataset, []).append(chosen)

    domain_slices: dict[str, dict[str, Any]] = {}
    for domain in sorted(grouped_rows):
        d_rows = grouped_rows[domain]
        d_ad_metrics, _ = evaluate_choices_copy(d_rows, grouped_choices[domain])
        d_inc_metrics, _ = evaluate_choices_copy(d_rows, [incumbent] * len(d_rows))
        d_inc_cost = d_inc_metrics["mean_cost"]
        d_savings_pct = (
            (1.0 - d_ad_metrics["mean_cost"] / d_inc_cost) * 100.0
            if (d_inc_cost and d_inc_cost > 0)
            else 0.0
        )
        domain_slices[domain] = {
            "adaptive": d_ad_metrics,
            "incumbent": d_inc_metrics,
            "cost_savings_pct": d_savings_pct,
        }

    slice_count_sum = sum(s["adaptive"]["count"] for s in domain_slices.values())
    slice_misses_sum = sum(s["adaptive"]["solvable_misses"] for s in domain_slices.values())
    slice_imp_calls_sum = sum(s["adaptive"]["impossible_calls"] for s in domain_slices.values())
    accounting_conserved = (
        slice_count_sum == adaptive_tm["count"]
        and slice_misses_sum == adaptive_tm["solvable_misses"]
        and slice_imp_calls_sum == adaptive_tm["impossible_calls"]
    )

    inc_cost = incumbent_tm["mean_cost"]
    cost_savings_pct = (1.0 - adaptive_tm["mean_cost"] / inc_cost) * 100.0 if (inc_cost and inc_cost > 0) else 0.0
    projected_savings_per_100k_usd = (inc_cost - adaptive_tm["mean_cost"]) * 100_000.0
    adaptive_projected_spend_per_100k_usd = adaptive_tm["mean_cost"] * 100_000.0

    solvable_count = sum(1 for row in test_rows if not row.impossible)
    impossible_count = sum(1 for row in test_rows if row.impossible)
    solvable_miss_rate = adaptive_tm["solvable_misses"] / solvable_count if solvable_count > 0 else 0.0
    impossible_call_rate = adaptive_tm["impossible_calls"] / impossible_count if impossible_count > 0 else 0.0

    worst_domain = min(
        sorted(domain_slices),
        key=lambda d: (domain_slices[d]["adaptive"]["routing_accuracy"], d),
    )
    worst_domain_routing_accuracy = domain_slices[worst_domain]["adaptive"]["routing_accuracy"]

    checks = {
        "min_routing_accuracy": {
            "observed": adaptive_tm["routing_accuracy"],
            "threshold": policy["min_routing_accuracy"],
            "passed": adaptive_tm["routing_accuracy"] >= policy["min_routing_accuracy"],
        },
        "max_solvable_miss_rate": {
            "observed": solvable_miss_rate,
            "threshold": policy["max_solvable_miss_rate"],
            "passed": solvable_miss_rate <= policy["max_solvable_miss_rate"],
        },
        "max_impossible_call_rate": {
            "observed": impossible_call_rate,
            "threshold": policy["max_impossible_call_rate"],
            "passed": impossible_call_rate <= policy["max_impossible_call_rate"],
        },
        "min_cost_savings_pct": {
            "observed": cost_savings_pct,
            "threshold": policy["min_cost_savings_pct"],
            "passed": cost_savings_pct >= policy["min_cost_savings_pct"],
        },
        "min_worst_domain_routing_accuracy": {
            "observed": worst_domain_routing_accuracy,
            "threshold": policy["min_worst_domain_routing_accuracy"],
            "passed": worst_domain_routing_accuracy >= policy["min_worst_domain_routing_accuracy"],
        },
    }
    failed_checks = sorted(name for name, item in checks.items() if not item["passed"])
    decision = "PROMOTE" if not failed_checks else "HOLD"

    positive_regret_rows = sorted(
        (copy.deepcopy(r) for r in audit_rows if r["regret"] is not None and r["regret"] > 0),
        key=lambda r: (-r["regret"], r["id"]),
    )
    miss_rows = sorted(
        (copy.deepcopy(r) for r in audit_rows if r["solvable_miss"] or (r["impossible"] and r["model"] is not None)),
        key=lambda r: (-r["cost"], r["id"]),
    )
    null_regret_on_non_correct = all((r["regret"] is None) for r in audit_rows if not r["correct"])
    total_correct_regret_usd = fsum(r["regret"] for r in audit_rows if r["regret"] is not None)

    return {
        "decision": decision,
        "failed_checks": failed_checks,
        "gate_policy": copy.deepcopy(policy),
        "gate_checks": checks,
        "incumbent_model": incumbent,
        "accounting_conserved": accounting_conserved,
        "null_regret_on_non_correct": null_regret_on_non_correct,
        "global_test": adaptive_tm,
        "incumbent_test": incumbent_tm,
        "domain_slices": domain_slices,
        "worst_domain": worst_domain,
        "regret_audit": {
            "mean_correct_regret_usd": adaptive_tm["mean_correct_regret"],
            "total_correct_regret_usd": total_correct_regret_usd,
            "positive_regret_count": len(positive_regret_rows),
            "top_regret_requests": positive_regret_rows[:5],
            "top_miss_requests": miss_rows[:5],
        },
        "spend_projection": {
            "cost_savings_vs_incumbent_pct": cost_savings_pct,
            "projected_savings_per_100k_usd": projected_savings_per_100k_usd,
            "adaptive_spend_per_100k_usd": adaptive_projected_spend_per_100k_usd,
            "adaptive_solvable_miss_rate": solvable_miss_rate,
            "adaptive_impossible_call_rate": impossible_call_rate,
        },
    }


def run_tuned_raw_logit_shadow_gate(
    splits: dict[str, list[Row]],
    prices: dict[str, list[float | int]],
    *,
    budget: float = 0.0015,
    min_recall: float = 0.70,
    min_coverage: float = 0.50,
    incumbent_model: str | None = None,
    gate_policy: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Fair apples-to-apples shadow-gate baseline using a 441-point selection-tuned raw-logit grid.

    Tunes `(confidence_threshold, abstain_floor)` on the identical `selection` split under
    identical budget, recall, and coverage constraints (skipping per-model Platt calibration,
    learned multivariate abstention, and token-volume cost profiling), then runs the exact
    same per-domain slice audit and 5-check Go/No-Go release gate as Switchcraft.
    """
    require_nonempty_splits(splits, ("selection", "test"))
    budget = require_finite_float(budget, "budget", minimum=0.0)
    min_recall = require_finite_float(min_recall, "min_recall", minimum=0.0, maximum=1.0)
    min_coverage = require_finite_float(min_coverage, "min_coverage", minimum=0.0, maximum=1.0)
    policy = _validate_gate_policy(gate_policy)

    unit_rates = advertised_unit_rates(prices)
    if incumbent_model is None:
        incumbent = max(unit_rates, key=lambda m: (unit_rates[m], m))
    else:
        incumbent = require_nonempty_str(incumbent_model, "incumbent_model", strict_whitespace=True)
        if incumbent not in unit_rates:
            raise ValueError(f"incumbent_model {incumbent!r} not in available models {sorted(unit_rates)}")

    sel_rows = splits["selection"]
    if not any(r.decisive for r in sel_rows) or not any(r.impossible for r in sel_rows):
        raise ValueError("selection needs both decisive and impossible requests")

    raw_sel = [{m: sigmoid(r.logits[m]) for m in sorted(r.logits)} for r in sel_rows]
    raw_max_sel = [max(probs.values()) for probs in raw_sel]

    best_key = None
    best_pair: tuple[float, float, float] | None = None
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
        sel_cost = float(sel_metrics["mean_cost"])
        if sel_cost > budget:
            continue
        if (sel_metrics["impossible_recall"] or 0.0) < min_recall or (sel_metrics["coverage"] or 0.0) < min_coverage:
            continue
        key = (
            sel_metrics["decisive_accuracy"],
            sel_metrics["routing_accuracy"],
            sel_metrics["answer_accuracy"],
            -sel_cost,
        )
        if best_key is None or key > best_key:
            best_key = key
            best_pair = (conf, abstain_floor, sel_cost)

    if best_pair is None:
        return {
            "name": "tuned_raw_logit_shadow_gate",
            "feasible": False,
            "decision": "HOLD",
            "reason": "no feasible raw-logit threshold pair",
        }

    conf, abstain_floor, sel_cost = best_pair
    test_rows = splits["test"]
    test_choices = [
        unit_price_raw_logit_choice(row, unit_rates, conf, abstain_floor)[0]
        for row in test_rows
    ]
    gate_report = _evaluate_shadow_gate_core(test_rows, test_choices, incumbent, policy)
    return {
        "name": "tuned_raw_logit_shadow_gate",
        "feasible": True,
        "confidence_threshold": conf,
        "abstain_floor": abstain_floor,
        "selection_mean_cost": sel_cost,
        "test_metrics": copy.deepcopy(gate_report["global_test"]),
        **gate_report,
    }


def run_switchcraft_shadow_gate(
    splits: dict[str, list[Row]],
    *,
    budget: float = 0.0015,
    min_recall: float = 0.70,
    min_coverage: float = 0.50,
    incumbent_model: str | None = None,
    gate_policy: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Execute the core Switchcraft shadow experiment, slice audit, regret analysis, and release gate."""
    require_nonempty_splits(splits)
    budget = require_finite_float(budget, "budget", minimum=0.0)
    min_recall = require_finite_float(min_recall, "min_recall", minimum=0.0, maximum=1.0)
    min_coverage = require_finite_float(min_coverage, "min_coverage", minimum=0.0, maximum=1.0)
    policy = _validate_gate_policy(gate_policy)
    exp = experiment(splits, budget=budget, min_recall=min_recall, min_coverage=min_coverage)

    if incumbent_model is None:
        incumbent = max(exp["profile"], key=lambda m: (exp["profile"][m], m))
    else:
        incumbent = require_nonempty_str(incumbent_model, "incumbent_model", strict_whitespace=True)
        if incumbent not in exp["profile"]:
            raise ValueError(f"incumbent_model {incumbent!r} not in available models {sorted(exp['profile'])}")

    test_rows = splits["test"]
    cal = Calibration.from_dict(exp["calibration"])
    sel_r = exp["selection"]["reliability"]
    sel_a = exp["selection"]["abstain"]

    replayed_models = [
        route(dict(probs), no_sol, exp["profile"], sel_r, sel_a).model
        for probs, no_sol in (cal.predict(row.logits) for row in test_rows)
    ]
    audit_models = [entry["model"] for entry in exp["audit"]]
    online_replay_exact = replayed_models == audit_models

    gate_report = _evaluate_shadow_gate_core(
        test_rows,
        audit_models,
        incumbent,
        policy,
        global_summary=exp["test"],
        global_audit=exp["audit"],
        incumbent_summary=exp["fixed_models"][incumbent],
    )
    return {
        "online_replay_exact": online_replay_exact,
        "selection": copy.deepcopy(exp["selection"]),
        "profile": copy.deepcopy(exp["profile"]),
        "calibration": copy.deepcopy(exp["calibration"]),
        **gate_report,
    }


def run_shadow_audit(
    splits: dict[str, list[Row]],
    prices: dict[str, list[float | int]],
    *,
    budget: float = 0.0015,
    min_recall: float = 0.70,
    min_coverage: float = 0.50,
    incumbent_model: str | None = None,
    gate_policy: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run Switchcraft shadow release gate alongside the fair selection-tuned raw-logit baseline."""
    core = run_switchcraft_shadow_gate(
        splits,
        budget=budget,
        min_recall=min_recall,
        min_coverage=min_coverage,
        incumbent_model=incumbent_model,
        gate_policy=gate_policy,
    )
    baseline = run_tuned_raw_logit_shadow_gate(
        splits,
        prices,
        budget=budget,
        min_recall=min_recall,
        min_coverage=min_coverage,
        incumbent_model=core["incumbent_model"],
        gate_policy=gate_policy,
    )
    core["tuned_raw_logit_baseline"] = baseline
    if baseline["feasible"]:
        base_tm = baseline["test_metrics"]
        core["spend_projection"]["baseline_spend_per_100k_usd"] = base_tm["mean_cost"] * 100_000.0
        core["spend_projection"]["baseline_solvable_miss_rate"] = baseline["spend_projection"][
            "adaptive_solvable_miss_rate"
        ]
        core["spend_projection"]["baseline_impossible_call_rate"] = baseline["spend_projection"][
            "adaptive_impossible_call_rate"
        ]
    else:
        core["spend_projection"]["baseline_spend_per_100k_usd"] = None
        core["spend_projection"]["baseline_solvable_miss_rate"] = None
        core["spend_projection"]["baseline_impossible_call_rate"] = None
    return core


def run_use_case(
    *,
    seed: int = 42,
    scale: int = 1,
    budget: float = 0.0015,
    min_recall: float = 0.70,
    min_coverage: float = 0.50,
    incumbent_model: str | None = None,
    gate_policy: Any = None,
    trace_document: Any = None,
) -> dict[str, Any]:
    """Run Use Case 3 end-to-end with strict validation and defensive isolation."""
    seed = require_int(seed, "seed")
    scale = require_int(scale, "scale", minimum=1, maximum=25)
    budget = require_finite_float(budget, "budget", minimum=0.0)
    min_recall = require_finite_float(min_recall, "min_recall", minimum=0.0, maximum=1.0)
    min_coverage = require_finite_float(min_coverage, "min_coverage", minimum=0.0, maximum=1.0)
    validated_policy = _validate_gate_policy(gate_policy)

    if trace_document is None:
        doc = build_erp_shadow_traces(seed=seed, scale=scale)
        splits = parse(doc)
        chosen_incumbent = DEFAULT_INCUMBENT_MODEL if incumbent_model is None else incumbent_model
    else:
        doc, splits = parse_trace_document(trace_document, name="trace_document")
        chosen_incumbent = incumbent_model

    analysis = run_shadow_audit(
        splits,
        doc["prices"],
        budget=budget,
        min_recall=min_recall,
        min_coverage=min_coverage,
        incumbent_model=chosen_incumbent,
        gate_policy=validated_policy,
    )

    ad_tm = analysis["global_test"]
    base = analysis["tuned_raw_logit_baseline"]
    base_tm = base["test_metrics"] if base["feasible"] else None
    proj = analysis["spend_projection"]

    metrics = round_metrics(
        {
            "decision": analysis["decision"],
            "test_records": ad_tm["count"],
            "domains_audited": len(analysis["domain_slices"]),
            "online_replay_exact": analysis["online_replay_exact"],
            "accounting_conserved": analysis["accounting_conserved"],
            "adaptive_routing_accuracy": ad_tm["routing_accuracy"],
            "adaptive_decisive_accuracy": ad_tm["decisive_accuracy"],
            "adaptive_impossible_recall": ad_tm["impossible_recall"],
            "adaptive_mean_cost_usd": ad_tm["mean_cost"],
            "adaptive_mean_correct_regret_usd": ad_tm["mean_correct_regret"],
            "adaptive_solvable_misses": ad_tm["solvable_misses"],
            "adaptive_impossible_calls": ad_tm["impossible_calls"],
            "incumbent_mean_cost_usd": analysis["incumbent_test"]["mean_cost"],
            "cost_savings_vs_incumbent_pct": proj["cost_savings_vs_incumbent_pct"],
            "projected_savings_per_100k_usd": proj["projected_savings_per_100k_usd"],
            "worst_domain_routing_accuracy": analysis["domain_slices"][analysis["worst_domain"]]["adaptive"][
                "routing_accuracy"
            ],
            "baseline_feasible": base["feasible"],
            "baseline_decision": base["decision"],
            "baseline_routing_accuracy": base_tm["routing_accuracy"] if base_tm else None,
            "baseline_solvable_misses": base_tm["solvable_misses"] if base_tm else None,
            "baseline_impossible_calls": base_tm["impossible_calls"] if base_tm else None,
            "routing_accuracy_gain_vs_baseline": (
                ad_tm["routing_accuracy"] - base_tm["routing_accuracy"] if base_tm else None
            ),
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
