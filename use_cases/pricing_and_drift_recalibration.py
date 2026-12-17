"""Use Case 2: Provider rate-card shock and confidence-drift recalibration audit.

Simulates a production DevOps incident-triage gateway experiencing a simultaneous vendor
pricing/verbosity shock and model logit calibration drift. Exercises `Calibration.to_dict`
and `Calibration.from_dict` for the deployed artifact, then evaluates three operational
responses on the exact same post-shift held-out split:
  1. `stale_policy`: unchanged pre-shift profile, calibration, and thresholds;
  2. `reprofile_only`: refreshed token-cost profile and re-tuned thresholds with stale calibration;
  3. `full_recalibration`: full Switchcraft profile, Platt + abstention recalibration, and re-tuning.
"""

from __future__ import annotations

import copy
import json
import random
from typing import Any

from routing.calibrate import Calibration, calibrate
from routing.data import Row, parse
from routing.policy import profile, route, tune

from ._common import (
    clone_decision,
    evaluate_choices_copy,
    parse_trace_document,
    require_finite_float,
    require_int,
    require_nonempty_splits,
    round_metrics,
)

SLUG = "pricing_and_drift_recalibration"
TITLE = "Provider Rate-Card Shock & Confidence-Drift Recalibration Audit"
SUMMARY = (
    "Measures production degradation after vendor pricing hikes and logit confidence drift, "
    "quantifying recovery from cost re-profiling alone versus full Switchcraft recalibration."
)

_PRE_PRICES: dict[str, list[float]] = {
    "flash_ops": [0.50, 2.00],
    "balanced_ops": [1.50, 5.00],
    "deep_ops": [6.00, 15.00],
}

_PRE_TOKENS: dict[str, tuple[int, int]] = {
    "flash_ops": (100, 50),
    "balanced_ops": (100, 95),
    "deep_ops": (100, 120),
}

_SPLIT_GROUP_MULTIPLIERS: tuple[tuple[str, int], ...] = (
    ("profile", 5),
    ("calibration", 10),
    ("selection", 8),
    ("test", 10),
)

_OPS_PROMPTS: dict[str, tuple[str, ...]] = {
    "easy_metric": (
        "Fetch current CPU utilization rollup for cluster",
        "Check healthy replica count for deployment",
        "Read p95 gateway latency over last 15m for service",
        "List open pager acknowledgments for team",
    ),
    "medium_runbook": (
        "Correlate ingress 502 spike with recent config rollout for service",
        "Validate connection-pool exhaustion remediation steps for database",
        "Inspect dead-letter queue retry backlog and shard skew for topic",
        "Verify canary rollback readiness across availability zones for app",
    ),
    "hard_rca": (
        "Trace cascading lock contention across distributed ledger shards for incident",
        "Diagnose intermittent TLS handshake reset across mesh sidecars for incident",
        "Isolate cross-region replication lag root cause under failover for incident",
        "Reconstruct multi-hop IAM token expiration failure chain for incident",
    ),
    "impossible_alert": (
        "Fix the weird production slowdown somebody mentioned in chat for ticket",
        "Check why the thing broke earlier without any service name for ticket",
        "Restart whichever node feels unhealthy right now for ticket",
        "Explain the missing graph from an unknown environment for ticket",
    ),
}


def _generate_epoch_document(
    *,
    rng: random.Random,
    epoch_tag: str,
    scale: int,
    prices: dict[str, list[float]],
    token_means: dict[str, tuple[int, int]],
    logit_drift_shift: float,
) -> dict[str, Any]:
    archetypes = ("easy_metric", "medium_runbook", "hard_rca", "impossible_alert")
    records: list[dict[str, Any]] = []
    global_idx = 0
    drifted = logit_drift_shift > 0.0

    for split_name, base_per_archetype in _SPLIT_GROUP_MULTIPLIERS:
        per_archetype = base_per_archetype * scale
        for idx in range(per_archetype):
            for arch in archetypes:
                global_idx += 1
                templates = _OPS_PROMPTS[arch]
                template = templates[(idx + global_idx) % len(templates)]
                dataset = "infra_metrics" if arch in ("easy_metric", "impossible_alert") else "incident_runbook"
                req_id = f"{epoch_tag}_{split_name[0]}{global_idx:04d}"
                request_text = f"{template} {epoch_tag.upper()}-{split_name.upper()[:3]}-{global_idx:04d}"

                if not drifted:
                    if arch == "easy_metric":
                        means = {"flash_ops": 3.1, "balanced_ops": 3.0, "deep_ops": 3.3}
                        labels = {"flash_ops": 1, "balanced_ops": 1, "deep_ops": 1}
                    elif arch == "medium_runbook":
                        means = {"flash_ops": -2.6, "balanced_ops": 3.1, "deep_ops": 3.2}
                        labels = {"flash_ops": 0, "balanced_ops": 1, "deep_ops": 1}
                    elif arch == "hard_rca":
                        means = {"flash_ops": -2.7, "balanced_ops": -2.5, "deep_ops": 3.4}
                        labels = {"flash_ops": 0, "balanced_ops": 0, "deep_ops": 1}
                    else:
                        means = {"flash_ops": -2.8, "balanced_ops": -2.6, "deep_ops": -2.7}
                        labels = {"flash_ops": 0, "balanced_ops": 0, "deep_ops": 0}
                else:
                    # Realistic post-checkpoint drift:
                    # - `flash_ops` becomes overconfident on wrong/impossible prompts (+shift)
                    # - `balanced_ops` suffers a calibration sign/offset shift (correct logits drop below 0,
                    #   wrong logits drop further) so stale Platt severely underestimates it while fresh Platt
                    #   recovers clean separation.
                    # - `deep_ops` shifts moderately overconfident on impossible alerts, breaking stale abstention.
                    s = logit_drift_shift
                    if arch == "easy_metric":
                        means = {"flash_ops": 3.2 + 0.5 * s, "balanced_ops": 3.0 - 0.85 * s, "deep_ops": 3.5}
                        labels = {"flash_ops": 1, "balanced_ops": 1, "deep_ops": 1}
                    elif arch == "medium_runbook":
                        means = {"flash_ops": -2.6 + s, "balanced_ops": 3.1 - 0.90 * s, "deep_ops": 3.3}
                        labels = {"flash_ops": 0, "balanced_ops": 1, "deep_ops": 1}
                    elif arch == "hard_rca":
                        means = {"flash_ops": -2.7 + s, "balanced_ops": -2.5 - 0.65 * s, "deep_ops": 3.6}
                        labels = {"flash_ops": 0, "balanced_ops": 0, "deep_ops": 1}
                    else:
                        means = {"flash_ops": -2.8 + 1.05 * s, "balanced_ops": -2.6 - 0.65 * s, "deep_ops": -2.7 + 0.95 * s}
                        labels = {"flash_ops": 0, "balanced_ops": 0, "deep_ops": 0}

                    # Add one natural borderline observation on non-profile splits.
                    if split_name != "profile" and idx == per_archetype - 1 and arch == "hard_rca":
                        means["balanced_ops"] = 3.1 - 0.90 * s

                models_payload: dict[str, list[Any]] = {}
                for model_name in sorted(prices):
                    base_in, base_out = token_means[model_name]
                    in_tok = max(20, int(round(base_in * rng.uniform(0.90, 1.12))))
                    out_tok = max(15, int(round(base_out * rng.uniform(0.90, 1.12))))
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
        "prices": {k: list(v) for k, v in sorted(prices.items())},
        "records": records,
    }


def build_devops_lifecycle_traces(
    seed: int = 42,
    scale: int = 1,
    *,
    price_shock_multiplier: float = 4.5,
    logit_drift_shift: float = 3.8,
) -> dict[str, dict[str, Any]]:
    """Build matched pre-shift and post-shift DevOps incident-triage trace documents."""
    seed = require_int(seed, "seed")
    scale = require_int(scale, "scale", minimum=1, maximum=25)
    price_shock_multiplier = require_finite_float(
        price_shock_multiplier, "price_shock_multiplier", minimum=1.0, maximum=50.0
    )
    logit_drift_shift = require_finite_float(logit_drift_shift, "logit_drift_shift", minimum=0.0, maximum=15.0)

    rng_pre = random.Random(seed)
    rng_post = random.Random(seed + 10_000)

    pre_doc = _generate_epoch_document(
        rng=rng_pre,
        epoch_tag="pre",
        scale=scale,
        prices=_PRE_PRICES,
        token_means=_PRE_TOKENS,
        logit_drift_shift=0.0,
    )

    post_prices = {
        "flash_ops": [
            round(_PRE_PRICES["flash_ops"][0] * price_shock_multiplier, 6),
            round(_PRE_PRICES["flash_ops"][1] * price_shock_multiplier, 6),
        ],
        "balanced_ops": list(_PRE_PRICES["balanced_ops"]),
        "deep_ops": list(_PRE_PRICES["deep_ops"]),
    }
    post_tokens = {
        "flash_ops": (100, 145),
        "balanced_ops": (100, 95),
        "deep_ops": (100, 120),
    }
    post_doc = _generate_epoch_document(
        rng=rng_post,
        epoch_tag="post",
        scale=scale,
        prices=post_prices,
        token_means=post_tokens,
        logit_drift_shift=logit_drift_shift,
    )

    return {"pre_shift": pre_doc, "post_shift": post_doc}


def dispatch_and_score(
    rows: list[Row],
    calibration: Calibration,
    profiled_costs: dict[str, float],
    reliability: float,
    abstain: float,
) -> dict[str, Any]:
    if not rows:
        raise ValueError("rows must not be empty")
    reliability = require_finite_float(reliability, "reliability", minimum=0.0, maximum=1.0)
    abstain = require_finite_float(abstain, "abstain", minimum=0.0, maximum=1.0)
    decisions = [
        route(dict(probs), no_sol, profiled_costs, reliability, abstain)
        for probs, no_sol in (calibration.predict(r.logits) for r in rows)
    ]
    summary, audit = evaluate_choices_copy(rows, (d.model for d in decisions))
    dispatch_counts: dict[str, int] = {"abstain": 0}
    for model_name in sorted(profiled_costs):
        dispatch_counts[model_name] = 0
    for dec in decisions:
        key = "abstain" if dec.model is None else dec.model
        dispatch_counts[key] = dispatch_counts.get(key, 0) + 1
    return {
        "thresholds": {"reliability": reliability, "abstain": abstain},
        "test_metrics": summary,
        "dispatch_counts": dispatch_counts,
        "sample_decisions": [clone_decision(d) for d in decisions[:4]],
        "audit_count": len(audit),
    }


def run_reprofile_only_refresh(
    post_splits: dict[str, list[Row]],
    deployed_cal: Calibration,
    *,
    budget: float = 0.0014,
    min_recall: float = 0.70,
    min_coverage: float = 0.45,
) -> dict[str, Any]:
    """Intermediate baseline: refresh token-cost profile and thresholds while reusing stale calibration."""
    require_nonempty_splits(post_splits, ("profile", "selection", "test"), name="post_splits")
    budget = require_finite_float(budget, "budget", minimum=0.0)
    min_recall = require_finite_float(min_recall, "min_recall", minimum=0.0, maximum=1.0)
    min_coverage = require_finite_float(min_coverage, "min_coverage", minimum=0.0, maximum=1.0)
    post_profile = profile(post_splits["profile"])
    sel_rows = post_splits["selection"]
    if not any(r.decisive for r in sel_rows) or not any(r.impossible for r in sel_rows):
        raise ValueError("selection needs both decisive and impossible requests")
    try:
        reprofile_sel = tune(
            sel_rows,
            deployed_cal,
            post_profile,
            budget=budget,
            min_recall=min_recall,
            min_coverage=min_coverage,
        )
    except ValueError as exc:
        if str(exc) != "no feasible threshold pair":
            raise
        return {"feasible": False, "reason": str(exc), "post_shift_profile": copy.deepcopy(post_profile)}
    return {
        "feasible": True,
        "post_shift_profile": copy.deepcopy(post_profile),
        "selection_mean_profiled_cost": reprofile_sel["mean_profiled_cost"],
        **dispatch_and_score(
            post_splits["test"],
            deployed_cal,
            post_profile,
            reprofile_sel["reliability"],
            reprofile_sel["abstain"],
        ),
    }


def run_full_recalibration_refresh(
    post_splits: dict[str, list[Row]],
    *,
    budget: float = 0.0014,
    min_recall: float = 0.70,
    min_coverage: float = 0.45,
) -> dict[str, Any]:
    """Full Switchcraft refresh: re-profile costs, recalibrate Platt + abstention, and re-tune thresholds."""
    require_nonempty_splits(post_splits, name="post_splits")
    budget = require_finite_float(budget, "budget", minimum=0.0)
    min_recall = require_finite_float(min_recall, "min_recall", minimum=0.0, maximum=1.0)
    min_coverage = require_finite_float(min_coverage, "min_coverage", minimum=0.0, maximum=1.0)
    post_profile = profile(post_splits["profile"])
    post_cal = calibrate(post_splits["calibration"])
    full_sel = tune(
        post_splits["selection"],
        post_cal,
        post_profile,
        budget=budget,
        min_recall=min_recall,
        min_coverage=min_coverage,
    )
    return {
        "feasible": True,
        "post_shift_profile": copy.deepcopy(post_profile),
        "calibration": post_cal.to_dict(),
        "selection_mean_profiled_cost": full_sel["mean_profiled_cost"],
        **dispatch_and_score(
            post_splits["test"],
            post_cal,
            post_profile,
            full_sel["reliability"],
            full_sel["abstain"],
        ),
    }


def run_recalibration_audit(
    pre_splits: dict[str, list[Row]],
    post_splits: dict[str, list[Row]],
    *,
    budget: float = 0.0014,
    min_recall: float = 0.70,
    min_coverage: float = 0.45,
) -> dict[str, Any]:
    """Compare stale deployed router, cost-reprofile-only, and full recalibration on post-shift traces."""
    require_nonempty_splits(pre_splits, name="pre_splits")
    require_nonempty_splits(post_splits, name="post_splits")
    budget = require_finite_float(budget, "budget", minimum=0.0)
    min_recall = require_finite_float(min_recall, "min_recall", minimum=0.0, maximum=1.0)
    min_coverage = require_finite_float(min_coverage, "min_coverage", minimum=0.0, maximum=1.0)
    pre_models = sorted(pre_splits["profile"][0].logits)
    post_models = sorted(post_splits["profile"][0].logits)
    if pre_models != post_models:
        raise ValueError("pre_shift and post_shift traces must share the exact same model set")

    pre_profile = profile(pre_splits["profile"])
    pre_cal_fitted = calibrate(pre_splits["calibration"])
    serialized_cal = json.loads(json.dumps(pre_cal_fitted.to_dict(), allow_nan=False))
    deployed_cal = Calibration.from_dict(serialized_cal)
    serialization_exact = deployed_cal == pre_cal_fitted

    pre_selection = tune(
        pre_splits["selection"],
        deployed_cal,
        pre_profile,
        budget=budget,
        min_recall=min_recall,
        min_coverage=min_coverage,
    )
    pre_baseline_test = dispatch_and_score(
        pre_splits["test"],
        deployed_cal,
        pre_profile,
        pre_selection["reliability"],
        pre_selection["abstain"],
    )

    post_test_rows = post_splits["test"]

    stale_post = dispatch_and_score(
        post_test_rows,
        deployed_cal,
        pre_profile,
        pre_selection["reliability"],
        pre_selection["abstain"],
    )

    reprofile_raw = run_reprofile_only_refresh(
        post_splits,
        deployed_cal,
        budget=budget,
        min_recall=min_recall,
        min_coverage=min_coverage,
    )
    post_profile = reprofile_raw.pop("post_shift_profile")
    reprofile_post = reprofile_raw

    full_raw = run_full_recalibration_refresh(
        post_splits,
        budget=budget,
        min_recall=min_recall,
        min_coverage=min_coverage,
    )
    full_raw.pop("post_shift_profile")
    recalibrated_dict = full_raw.pop("calibration")
    full_post = full_raw

    fixed_post = {
        name: evaluate_choices_copy(post_test_rows, [name] * len(post_test_rows))[0]
        for name in sorted(post_profile)
    }

    stale_tm = stale_post["test_metrics"]
    full_tm = full_post["test_metrics"]
    reprofile_tm = reprofile_post["test_metrics"] if reprofile_post["feasible"] else None

    cost_rank_before = sorted(pre_profile, key=lambda m: (pre_profile[m], m))
    cost_rank_after = sorted(post_profile, key=lambda m: (post_profile[m], m))

    return {
        "serialization_exact": serialization_exact,
        "pre_shift_profile": copy.deepcopy(pre_profile),
        "post_shift_profile": copy.deepcopy(post_profile),
        "cost_rank_before": cost_rank_before,
        "cost_rank_after": cost_rank_after,
        "cost_rank_changed": cost_rank_before != cost_rank_after,
        "pre_shift_baseline": pre_baseline_test,
        "policies_on_post_shift": {
            "stale_policy": stale_post,
            "reprofile_only": reprofile_post,
            "full_recalibration": full_post,
        },
        "fixed_models_on_post_shift": fixed_post,
        "recovery_deltas": {
            "routing_accuracy_gain_vs_stale": full_tm["routing_accuracy"] - stale_tm["routing_accuracy"],
            "decisive_accuracy_gain_vs_stale": (
                full_tm["decisive_accuracy"] - stale_tm["decisive_accuracy"]
                if (full_tm["decisive_accuracy"] is not None and stale_tm["decisive_accuracy"] is not None)
                else None
            ),
            "impossible_recall_gain_vs_stale": (
                full_tm["impossible_recall"] - stale_tm["impossible_recall"]
                if (full_tm["impossible_recall"] is not None and stale_tm["impossible_recall"] is not None)
                else None
            ),
            "impossible_calls_prevented_vs_stale": stale_tm["impossible_calls"] - full_tm["impossible_calls"],
            "solvable_misses_reduced_vs_stale": stale_tm["solvable_misses"] - full_tm["solvable_misses"],
            "mean_cost_delta_vs_stale": full_tm["mean_cost"] - stale_tm["mean_cost"],
            "routing_accuracy_gain_vs_reprofile_only": (
                full_tm["routing_accuracy"] - reprofile_tm["routing_accuracy"]
                if reprofile_tm is not None
                else None
            ),
            "cost_delta_vs_reprofile_only": (
                full_tm["mean_cost"] - reprofile_tm["mean_cost"]
                if reprofile_tm is not None
                else None
            ),
        },
        "deployed_calibration": deployed_cal.to_dict(),
        "recalibrated_model": recalibrated_dict,
    }


def run_use_case(
    *,
    seed: int = 42,
    scale: int = 1,
    budget: float = 0.0014,
    min_recall: float = 0.70,
    min_coverage: float = 0.45,
    price_shock_multiplier: float = 4.5,
    logit_drift_shift: float = 3.8,
    pre_shift_document: Any = None,
    post_shift_document: Any = None,
) -> dict[str, Any]:
    """Run Use Case 2 end-to-end with strict validation and defensive isolation."""
    seed = require_int(seed, "seed")
    scale = require_int(scale, "scale", minimum=1, maximum=25)
    budget = require_finite_float(budget, "budget", minimum=0.0)
    min_recall = require_finite_float(min_recall, "min_recall", minimum=0.0, maximum=1.0)
    min_coverage = require_finite_float(min_coverage, "min_coverage", minimum=0.0, maximum=1.0)
    price_shock_multiplier = require_finite_float(
        price_shock_multiplier, "price_shock_multiplier", minimum=1.0, maximum=50.0
    )
    logit_drift_shift = require_finite_float(logit_drift_shift, "logit_drift_shift", minimum=0.0, maximum=15.0)

    if (pre_shift_document is None) != (post_shift_document is None):
        raise ValueError("pre_shift_document and post_shift_document must either both be provided or both omitted")

    if pre_shift_document is None:
        docs = build_devops_lifecycle_traces(
            seed=seed,
            scale=scale,
            price_shock_multiplier=price_shock_multiplier,
            logit_drift_shift=logit_drift_shift,
        )
        pre_splits = parse(docs["pre_shift"])
        post_splits = parse(docs["post_shift"])
    else:
        _, pre_splits = parse_trace_document(pre_shift_document, name="pre_shift_document")
        _, post_splits = parse_trace_document(post_shift_document, name="post_shift_document")

    analysis = run_recalibration_audit(
        pre_splits,
        post_splits,
        budget=budget,
        min_recall=min_recall,
        min_coverage=min_coverage,
    )

    stale_tm = analysis["policies_on_post_shift"]["stale_policy"]["test_metrics"]
    reprofile_entry = analysis["policies_on_post_shift"]["reprofile_only"]
    full_tm = analysis["policies_on_post_shift"]["full_recalibration"]["test_metrics"]
    deltas = analysis["recovery_deltas"]

    metrics = round_metrics(
        {
            "post_shift_test_records": len(post_splits["test"]),
            "serialization_exact": analysis["serialization_exact"],
            "cost_rank_changed": analysis["cost_rank_changed"],
            "stale_routing_accuracy": stale_tm["routing_accuracy"],
            "stale_impossible_recall": stale_tm["impossible_recall"],
            "stale_mean_cost_usd": stale_tm["mean_cost"],
            "reprofile_only_feasible": reprofile_entry["feasible"],
            "reprofile_only_routing_accuracy": (
                reprofile_entry["test_metrics"]["routing_accuracy"] if reprofile_entry["feasible"] else None
            ),
            "reprofile_only_mean_cost_usd": (
                reprofile_entry["test_metrics"]["mean_cost"] if reprofile_entry["feasible"] else None
            ),
            "recalibrated_routing_accuracy": full_tm["routing_accuracy"],
            "recalibrated_decisive_accuracy": full_tm["decisive_accuracy"],
            "recalibrated_impossible_recall": full_tm["impossible_recall"],
            "recalibrated_mean_cost_usd": full_tm["mean_cost"],
            "routing_accuracy_gain_vs_stale": deltas["routing_accuracy_gain_vs_stale"],
            "routing_accuracy_gain_vs_reprofile_only": deltas["routing_accuracy_gain_vs_reprofile_only"],
            "impossible_calls_prevented_vs_stale": deltas["impossible_calls_prevented_vs_stale"],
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
