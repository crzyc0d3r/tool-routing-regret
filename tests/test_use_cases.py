"""Comprehensive offline unit, invariant, isolation, and benchmark tests for practical use cases."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

from routing.calibrate import Calibration, calibrate
from routing.data import FIXTURE, parse
from routing.metrics import evaluate
from routing.policy import Decision, experiment, profile, route, tune

from benchmarks.bench_use_cases import render_text as render_bench_text
from benchmarks.bench_use_cases import run_benchmarks
from use_cases import (
    USE_CASE_REGISTRY,
    budget_frontier_planner,
    get_use_case_runner,
    list_use_cases,
    pricing_and_drift_recalibration,
    run_all_use_cases,
    shadow_rollout_regret_audit,
)
from use_cases._common import (
    advertised_unit_rates,
    clone_decision,
    require_finite_float,
    unit_price_raw_logit_choice,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GRID_VALUES = tuple(k / 20.0 for k in range(21))


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra:
        env.update(extra)
    return env


class BudgetFrontierPlannerTests(unittest.TestCase):
    def test_end_to_end_frontier_inversions_and_baseline_differentiation(self):
        out = budget_frontier_planner.run_use_case(seed=42)
        self.assertEqual(out["slug"], "budget_frontier_planner")
        metrics = out["metrics"]
        res = out["result"]

        # Verify low-unit-rate verbosity trap is detected explicitly by profiled costs.
        profiled = res["profiled_costs"]
        unit_rates = res["advertised_unit_rates"]
        self.assertLess(unit_rates["budget_verbose"], unit_rates["nano_fast"])
        self.assertLess(unit_rates["budget_verbose"], unit_rates["mid_concise"])
        self.assertLess(profiled["nano_fast"], profiled["mid_concise"])
        self.assertLess(profiled["mid_concise"], profiled["budget_verbose"])
        self.assertLess(profiled["budget_verbose"], profiled["frontier_specialist"])

        inversions = res["verbosity_rank_inversions"]
        self.assertEqual(metrics["verbosity_rank_inversions"], 2)
        pairs = {(inv["cheaper_unit_rate_model"], inv["cheaper_profiled_model"]) for inv in inversions}
        self.assertEqual(pairs, {("budget_verbose", "nano_fast"), ("budget_verbose", "mid_concise")})
        for inv in inversions:
            self.assertGreater(inv["unit_rate_ratio"], 1.0)
            self.assertGreater(inv["profiled_cost_ratio"], 1.0)

        # Verify infeasible austere budget is reported explicitly alongside feasible tiers.
        self.assertEqual(metrics["budget_tiers_evaluated"], 5)
        self.assertEqual(metrics["infeasible_tiers"], 1)
        self.assertEqual(metrics["feasible_tiers"], 4)
        self.assertFalse(res["tiers"][0]["feasible"])
        self.assertIn("no feasible", res["tiers"][0]["reason"])

        # Verify Pareto frontier filters out duplicate/dominated tiers and orders by ascending mean_cost.
        frontier = res["pareto_frontier"]
        feasible = [t for t in res["tiers"] if t["feasible"]]
        self.assertEqual(len(frontier), 3)
        self.assertEqual(metrics["pareto_points"], 3)
        self.assertLess(len(frontier), len(feasible))
        frontier_keys = [
            (p["test_metrics"]["mean_cost"], p["test_metrics"]["routing_accuracy"], p["test_metrics"]["decisive_accuracy"])
            for p in frontier
        ]
        self.assertEqual(len(set(frontier_keys)), len(frontier_keys))
        costs = [p["test_metrics"]["mean_cost"] for p in frontier]
        self.assertEqual(costs, sorted(costs))
        for pt in frontier:
            p_cost = pt["test_metrics"]["mean_cost"]
            p_route = pt["test_metrics"]["routing_accuracy"]
            p_dec = pt["test_metrics"]["decisive_accuracy"]
            for other in feasible:
                o_cost = other["test_metrics"]["mean_cost"]
                o_route = other["test_metrics"]["routing_accuracy"]
                o_dec = other["test_metrics"]["decisive_accuracy"]
                strictly_dom = (
                    o_cost <= p_cost
                    and o_route >= p_route
                    and o_dec >= p_dec
                    and (o_cost < p_cost or o_route > p_route or o_dec > p_dec)
                )
                self.assertFalse(strictly_dom, f"Pareto point dominated by {other['budget']}")

        # Verify Switchcraft outperforms fixed specialist on cost, fixed cheap on decisive accuracy,
        # and the symmetric unit-price raw-logit baseline on feasible tiers and matched cost.
        fixed = res["fixed_models"]
        self.assertGreater(metrics["best_decisive_accuracy"], fixed["nano_fast"]["decisive_accuracy"] + 0.30)
        self.assertGreater(metrics["cost_savings_vs_priciest_fixed_pct"], 55.0)
        self.assertGreater(metrics["feasible_tiers"], metrics["baseline_feasible_tiers"])
        self.assertGreater(metrics["mean_cost_savings_vs_baseline_pct"], 10.0)
        self.assertGreaterEqual(metrics["mean_routing_accuracy_gain_vs_baseline"], 0.0)
        self.assertGreaterEqual(metrics["best_impossible_recall"], 0.90)

        # Verify UC1 selection-tuned baseline actually finds genuine tuned operating points on 0.05 grid.
        base_feasible = [t for t in res["baseline"]["tiers"] if t["feasible"]]
        self.assertEqual(len(base_feasible), 2)
        for bt in base_feasible:
            self.assertIn(bt["confidence_threshold"], GRID_VALUES)
            self.assertIn(bt["abstain_floor"], GRID_VALUES)
            self.assertLessEqual(bt["selection_mean_cost"], bt["budget"])
            self.assertGreaterEqual(bt["test_metrics"]["routing_accuracy"], 0.95)

    def test_extract_pareto_frontier_3d_dominance_dedup_and_generator_safety(self):
        # 1. Strict 2D dominance, cost dominance, and order-independent duplicate tie-breaking.
        synthetic_tiers = [
            {"budget": 0.0022, "test_metrics": {"mean_cost": 0.0009, "routing_accuracy": 0.95, "decisive_accuracy": 0.92}},
            {"budget": 0.0011, "test_metrics": {"mean_cost": 0.0009, "routing_accuracy": 0.95, "decisive_accuracy": 0.92}},
            {"budget": 0.0015, "test_metrics": {"mean_cost": 0.0012, "routing_accuracy": 0.90, "decisive_accuracy": 0.85}},
            {"budget": 0.0013, "test_metrics": {"mean_cost": 0.0010, "routing_accuracy": 0.95, "decisive_accuracy": 0.92}},
            {"budget": 0.0004, "test_metrics": {"mean_cost": 0.0003, "routing_accuracy": 0.80, "decisive_accuracy": 0.70}},
        ]
        frontier = budget_frontier_planner.extract_pareto_frontier(synthetic_tiers)
        self.assertEqual([p["budget"] for p in frontier], [0.0004, 0.0011])
        # Generator input must match list input identically.
        frontier_gen = budget_frontier_planner.extract_pareto_frontier(p for p in synthetic_tiers)
        self.assertEqual(frontier_gen, frontier)

        # 2. Explicit 3-objective dominance on decisive_accuracy (kills 2D-only Pareto mutants):
        # Equal routing_accuracy=0.90; tier 0.0012 strictly dominates 0.0010 and None on decisive_accuracy,
        # while tier 0.0015 trades higher cost for strictly higher decisive_accuracy=0.98 and must survive.
        tiers_3d = [
            {"budget": 0.0009, "test_metrics": {"mean_cost": 0.0005, "routing_accuracy": 0.90, "decisive_accuracy": None}},
            {"budget": 0.0010, "test_metrics": {"mean_cost": 0.0005, "routing_accuracy": 0.90, "decisive_accuracy": 0.80}},
            {"budget": 0.0012, "test_metrics": {"mean_cost": 0.0005, "routing_accuracy": 0.90, "decisive_accuracy": 0.95}},
            {"budget": 0.0015, "test_metrics": {"mean_cost": 0.0007, "routing_accuracy": 0.90, "decisive_accuracy": 0.98}},
        ]
        frontier_3d = budget_frontier_planner.extract_pareto_frontier(tiers_3d)
        self.assertEqual([p["budget"] for p in frontier_3d], [0.0012, 0.0015])

        # 3. Unsorted direct calls to run_switchcraft_frontier must break metric ties by lower budget.
        doc = budget_frontier_planner.build_support_desk_traces(seed=42, scale=1)
        splits = parse(doc)
        asc = budget_frontier_planner.run_switchcraft_frontier(
            splits, doc["prices"], [0.0011, 0.0022], min_recall=0.70, min_coverage=0.40
        )
        desc = budget_frontier_planner.run_switchcraft_frontier(
            splits, doc["prices"], [0.0022, 0.0011], min_recall=0.70, min_coverage=0.40
        )
        self.assertEqual(asc["best_operating_point"]["budget"], 0.0011)
        self.assertEqual(desc["best_operating_point"]["budget"], 0.0011)
        self.assertEqual([p["budget"] for p in asc["pareto_frontier"]], [0.0011])
        self.assertEqual([p["budget"] for p in desc["pareto_frontier"]], [0.0011])

    def test_independent_core_oracle_matches_frontier_output(self):
        doc = budget_frontier_planner.build_support_desk_traces(seed=42, scale=1)
        splits = parse(doc)
        out = budget_frontier_planner.run_use_case(seed=42, budgets=[0.00110])
        tier = out["result"]["tiers"][0]
        self.assertTrue(tier["feasible"])

        expected_profile = profile(splits["profile"])
        expected_cal = calibrate(splits["calibration"])
        expected_sel = tune(
            splits["selection"], expected_cal, expected_profile, budget=0.00110, min_recall=0.70, min_coverage=0.40
        )
        decisions = [
            route(*expected_cal.predict(r.logits), expected_profile, expected_sel["reliability"], expected_sel["abstain"])
            for r in splits["test"]
        ]
        expected_tm, _ = evaluate(splits["test"], [d.model for d in decisions])

        self.assertEqual(Calibration.from_dict(out["result"]["calibration"]), expected_cal)
        self.assertEqual(out["result"]["profiled_costs"], expected_profile)
        self.assertEqual(tier["reliability"], expected_sel["reliability"])
        self.assertEqual(tier["abstain"], expected_sel["abstain"])
        self.assertAlmostEqual(tier["test_metrics"]["routing_accuracy"], expected_tm["routing_accuracy"], places=6)
        self.assertAlmostEqual(tier["test_metrics"]["mean_cost"], expected_tm["mean_cost"], places=6)

    def test_custom_fixture_generator_helpers_and_direct_helper_validation(self):
        list_out = budget_frontier_planner.run_use_case(seed=7, budgets=[0.0005, 0.0015])
        gen_out = budget_frontier_planner.run_use_case(seed=7, budgets=(b for b in [0.0015, 0.0005]))
        self.assertEqual(list_out, gen_out)

        infeas = budget_frontier_planner.run_use_case(seed=42, budgets=[0.00001], min_coverage=0.50)
        self.assertEqual(infeas["metrics"]["feasible_tiers"], 0)
        self.assertEqual(infeas["metrics"]["infeasible_tiers"], 1)
        self.assertEqual(infeas["result"]["pareto_frontier"], [])
        self.assertIsNone(infeas["metrics"]["best_routing_accuracy"])

        zero_out = budget_frontier_planner.run_use_case(seed=42, budgets=[0.0], min_coverage=0.0)
        self.assertEqual(zero_out["metrics"]["feasible_tiers"], 1)
        self.assertEqual(zero_out["result"]["tiers"][0]["test_metrics"]["coverage"], 0.0)
        self.assertEqual(zero_out["result"]["tiers"][0]["test_metrics"]["mean_cost"], 0.0)

        fixture_doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
        custom = budget_frontier_planner.run_use_case(
            budgets=[0.0005, 0.0017],
            min_recall=0.55,
            min_coverage=0.0,
            trace_document=fixture_doc,
        )
        self.assertEqual(custom["metrics"]["feasible_tiers"], 2)
        self.assertGreaterEqual(custom["metrics"]["verbosity_rank_inversions"], 1)

        # Direct run_frontier_analysis must handle generator budgets without exhausting them before baseline.
        splits = parse(fixture_doc)
        fa_list = budget_frontier_planner.run_frontier_analysis(
            splits, fixture_doc["prices"], [0.0005, 0.0017], min_recall=0.55, min_coverage=0.0
        )
        fa_gen = budget_frontier_planner.run_frontier_analysis(
            splits, fixture_doc["prices"], (b for b in [0.0005, 0.0017]), min_recall=0.55, min_coverage=0.0
        )
        self.assertEqual(fa_gen, fa_list)
        self.assertEqual(len(fa_gen["baseline"]["tiers"]), 2)

        # Direct helpers must reject NaN/Inf/bool/negative/empty/duplicate/out-of-range inputs with ValueError.
        for fn in (
            budget_frontier_planner.run_switchcraft_frontier,
            budget_frontier_planner.run_unit_price_heuristic_frontier,
            budget_frontier_planner.run_frontier_analysis,
        ):
            for bad_budgets in ([], [0.001, 0.001], [float("nan")], [float("inf")], [-1.0], [True], [False]):
                with self.assertRaises(ValueError):
                    fn(splits, fixture_doc["prices"], bad_budgets, min_recall=0.5, min_coverage=0.0)
            for bad_rate in (float("nan"), float("inf"), -0.1, 1.5, True, False):
                with self.assertRaises(ValueError):
                    fn(splits, fixture_doc["prices"], [0.0017], min_recall=bad_rate, min_coverage=0.0)
                with self.assertRaises(ValueError):
                    fn(splits, fixture_doc["prices"], [0.0017], min_recall=0.5, min_coverage=bad_rate)

        bad_sel = dict(splits)
        bad_sel["selection"] = [r for r in splits["selection"] if not r.impossible]
        with self.assertRaisesRegex(ValueError, "decisive and impossible"):
            budget_frontier_planner.run_switchcraft_frontier(bad_sel, fixture_doc["prices"], [0.0017], min_recall=0.5)


class PricingAndDriftRecalibrationTests(unittest.TestCase):
    def test_end_to_end_rate_shock_drift_and_three_tier_recovery(self):
        out = pricing_and_drift_recalibration.run_use_case(seed=42)
        self.assertEqual(out["slug"], "pricing_and_drift_recalibration")
        metrics = out["metrics"]
        res = out["result"]

        self.assertTrue(metrics["serialization_exact"])
        self.assertTrue(metrics["cost_rank_changed"])
        self.assertEqual(res["cost_rank_before"][0], "flash_ops")
        self.assertEqual(res["cost_rank_after"][0], "balanced_ops")

        self.assertLess(metrics["stale_routing_accuracy"], 0.45)
        self.assertLess(metrics["stale_impossible_recall"], 0.45)

        self.assertTrue(metrics["reprofile_only_feasible"])
        self.assertGreater(metrics["reprofile_only_routing_accuracy"], metrics["stale_routing_accuracy"] + 0.25)
        self.assertGreater(metrics["recalibrated_routing_accuracy"], metrics["reprofile_only_routing_accuracy"] + 0.15)

        self.assertGreaterEqual(metrics["recalibrated_routing_accuracy"], 0.90)
        self.assertGreaterEqual(metrics["recalibrated_decisive_accuracy"], 0.90)
        self.assertGreaterEqual(metrics["recalibrated_impossible_recall"], 0.90)
        self.assertGreaterEqual(metrics["routing_accuracy_gain_vs_stale"], 0.50)
        self.assertGreaterEqual(metrics["impossible_calls_prevented_vs_stale"], 6)

        # Verify exact arithmetic consistency of recovery_deltas against policy test metrics.
        stale_tm = res["policies_on_post_shift"]["stale_policy"]["test_metrics"]
        reprof_tm = res["policies_on_post_shift"]["reprofile_only"]["test_metrics"]
        full_tm = res["policies_on_post_shift"]["full_recalibration"]["test_metrics"]
        deltas = res["recovery_deltas"]
        self.assertAlmostEqual(
            deltas["routing_accuracy_gain_vs_stale"],
            full_tm["routing_accuracy"] - stale_tm["routing_accuracy"],
            places=6,
        )
        self.assertAlmostEqual(
            deltas["routing_accuracy_gain_vs_reprofile_only"],
            full_tm["routing_accuracy"] - reprof_tm["routing_accuracy"],
            places=6,
        )
        self.assertEqual(
            deltas["impossible_calls_prevented_vs_stale"],
            stale_tm["impossible_calls"] - full_tm["impossible_calls"],
        )
        self.assertEqual(
            deltas["solvable_misses_reduced_vs_stale"],
            stale_tm["solvable_misses"] - full_tm["solvable_misses"],
        )

    def test_calibration_serialization_exact_precision_and_direct_helper_validation(self):
        docs = pricing_and_drift_recalibration.build_devops_lifecycle_traces(seed=42)
        pre_splits = parse(docs["pre_shift"])
        post_splits = parse(docs["post_shift"])
        exact_pre_cal = calibrate(pre_splits["calibration"])
        exact_post_cal = calibrate(post_splits["calibration"])

        out = pricing_and_drift_recalibration.run_use_case(seed=42)
        res = out["result"]

        restored_deployed = Calibration.from_dict(res["deployed_calibration"])
        restored_recal = Calibration.from_dict(res["recalibrated_model"])
        self.assertEqual(restored_deployed, exact_pre_cal)
        self.assertEqual(restored_recal, exact_post_cal)
        self.assertEqual(res["pre_shift_profile"], profile(pre_splits["profile"]))
        self.assertEqual(res["post_shift_profile"], profile(post_splits["profile"]))
        self.assertNotEqual(res["deployed_calibration"], res["recalibrated_model"])

        post_prof = profile(post_splits["profile"])
        thr = res["policies_on_post_shift"]["full_recalibration"]["thresholds"]
        decisions = [
            route(*restored_recal.predict(r.logits), post_prof, thr["reliability"], thr["abstain"])
            for r in post_splits["test"]
        ]
        expected_tm, _ = evaluate(post_splits["test"], [d.model for d in decisions])
        actual_tm = res["policies_on_post_shift"]["full_recalibration"]["test_metrics"]
        self.assertAlmostEqual(actual_tm["routing_accuracy"], expected_tm["routing_accuracy"], places=6)
        self.assertAlmostEqual(actual_tm["mean_cost"], expected_tm["mean_cost"], places=6)

        # All direct helpers must reject bool/NaN/Inf/negative/out-of-range args and empty splits with ValueError.
        for bad_val in (True, False, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                pricing_and_drift_recalibration.run_reprofile_only_refresh(post_splits, exact_pre_cal, budget=bad_val)
            with self.assertRaises(ValueError):
                pricing_and_drift_recalibration.run_full_recalibration_refresh(post_splits, budget=bad_val)
            with self.assertRaises(ValueError):
                pricing_and_drift_recalibration.run_recalibration_audit(pre_splits, post_splits, budget=bad_val)
        for bad_rate in (True, False, -0.1, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                pricing_and_drift_recalibration.run_full_recalibration_refresh(post_splits, min_recall=bad_rate)
            with self.assertRaises(ValueError):
                pricing_and_drift_recalibration.run_full_recalibration_refresh(post_splits, min_coverage=bad_rate)
            with self.assertRaises(ValueError):
                pricing_and_drift_recalibration.dispatch_and_score(
                    post_splits["test"], exact_post_cal, post_prof, bad_rate, 0.5
                )
        empty_pre = dict(pre_splits)
        empty_pre["profile"] = []
        with self.assertRaises(ValueError):
            pricing_and_drift_recalibration.run_recalibration_audit(empty_pre, post_splits)

    def test_custom_documents_and_model_mismatch_rejection(self):
        docs = pricing_and_drift_recalibration.build_devops_lifecycle_traces(seed=7)
        custom = pricing_and_drift_recalibration.run_use_case(
            pre_shift_document=docs["pre_shift"],
            post_shift_document=docs["post_shift"],
        )
        self.assertGreaterEqual(custom["metrics"]["recalibrated_routing_accuracy"], 0.90)

        with self.assertRaises(ValueError):
            pricing_and_drift_recalibration.run_use_case(pre_shift_document=docs["pre_shift"])

        bad_post = copy.deepcopy(docs["post_shift"])
        bad_post["prices"]["renamed_ops"] = bad_post["prices"].pop("deep_ops")
        for rec in bad_post["records"]:
            rec["models"]["renamed_ops"] = rec["models"].pop("deep_ops")
        with self.assertRaisesRegex(ValueError, "same model set"):
            pricing_and_drift_recalibration.run_use_case(
                pre_shift_document=docs["pre_shift"],
                post_shift_document=bad_post,
            )


class ShadowRolloutRegretAuditTests(unittest.TestCase):
    def test_end_to_end_shadow_gate_slices_regret_and_fair_baseline_differentiation(self):
        out = shadow_rollout_regret_audit.run_use_case(seed=42)
        self.assertEqual(out["slug"], "shadow_rollout_regret_audit")
        metrics = out["metrics"]
        res = out["result"]

        self.assertEqual(metrics["decision"], "PROMOTE")
        self.assertEqual(res["failed_checks"], [])
        self.assertTrue(metrics["online_replay_exact"])
        self.assertTrue(metrics["accounting_conserved"])
        self.assertTrue(res["null_regret_on_non_correct"])

        slices = res["domain_slices"]
        self.assertEqual(sorted(slices), ["approval_workflow", "compliance_check", "inventory_sql"])
        total_count = sum(s["adaptive"]["count"] for s in slices.values())
        total_misses = sum(s["adaptive"]["solvable_misses"] for s in slices.values())
        total_imp_calls = sum(s["adaptive"]["impossible_calls"] for s in slices.values())
        weighted_cost = sum(s["adaptive"]["mean_cost"] * s["adaptive"]["count"] for s in slices.values()) / total_count
        self.assertEqual(total_count, metrics["test_records"])
        self.assertEqual(total_misses, metrics["adaptive_solvable_misses"])
        self.assertEqual(total_imp_calls, metrics["adaptive_impossible_calls"])
        self.assertAlmostEqual(weighted_cost, metrics["adaptive_mean_cost_usd"], places=6)

        # Explicitly verify worst_domain selects the true minimum-accuracy slice (strictly below best slice).
        expected_worst = min(sorted(slices), key=lambda d: (slices[d]["adaptive"]["routing_accuracy"], d))
        best_slice_acc = max(s["adaptive"]["routing_accuracy"] for s in slices.values())
        self.assertEqual(res["worst_domain"], expected_worst)
        self.assertEqual(metrics["worst_domain_routing_accuracy"], slices[expected_worst]["adaptive"]["routing_accuracy"])
        self.assertLess(metrics["worst_domain_routing_accuracy"], best_slice_acc)

        self.assertGreater(metrics["cost_savings_vs_incumbent_pct"], 60.0)
        self.assertGreater(metrics["projected_savings_per_100k_usd"], 200.0)

        # Verify fair selection-tuned raw-logit shadow-gate baseline loses on accuracy and misses and hits HOLD.
        self.assertTrue(metrics["baseline_feasible"])
        self.assertEqual(metrics["baseline_decision"], "HOLD")
        self.assertGreater(metrics["routing_accuracy_gain_vs_baseline"], 0.10)
        self.assertGreater(metrics["baseline_solvable_misses"], metrics["adaptive_solvable_misses"] + 3)

    def test_independent_core_oracle_matches_regret_audit_and_triage_tables(self):
        doc = shadow_rollout_regret_audit.build_erp_shadow_traces(seed=42, scale=1)
        splits = parse(doc)
        expected_exp = experiment(splits, budget=0.0015, min_recall=0.70, min_coverage=0.50)

        out = shadow_rollout_regret_audit.run_use_case(seed=42)
        res = out["result"]
        metrics = out["metrics"]
        regret_audit = res["regret_audit"]

        # Verify exact serialized calibration and profiled cost preservation.
        self.assertEqual(Calibration.from_dict(res["calibration"]), calibrate(splits["calibration"]))
        self.assertEqual(res["profile"], profile(splits["profile"]))

        # Independently verify regret totals, positive_regret_count, top_regret_requests, and top_miss_requests.
        expected_pos = sorted(
            (r for r in expected_exp["audit"] if r["regret"] is not None and r["regret"] > 0),
            key=lambda r: (-r["regret"], r["id"]),
        )
        expected_misses = sorted(
            (r for r in expected_exp["audit"] if r["solvable_miss"] or (r["impossible"] and r["model"] is not None)),
            key=lambda r: (-r["cost"], r["id"]),
        )
        expected_total_regret = math.fsum(r["regret"] for r in expected_exp["audit"] if r["regret"] is not None)

        self.assertAlmostEqual(
            metrics["adaptive_mean_correct_regret_usd"], expected_exp["test"]["mean_correct_regret"], places=6
        )
        self.assertAlmostEqual(regret_audit["mean_correct_regret_usd"], expected_exp["test"]["mean_correct_regret"], places=6)
        self.assertAlmostEqual(regret_audit["total_correct_regret_usd"], expected_total_regret, places=6)
        self.assertEqual(regret_audit["positive_regret_count"], len(expected_pos))
        self.assertGreater(len(expected_pos), 0)
        self.assertGreater(len(expected_misses), 0)
        self.assertEqual(
            [r["id"] for r in regret_audit["top_regret_requests"]],
            [r["id"] for r in expected_pos[:5]],
        )
        self.assertTrue(all(r["regret"] > 0 for r in regret_audit["top_regret_requests"]))
        self.assertEqual(
            [r["id"] for r in regret_audit["top_miss_requests"]],
            [r["id"] for r in expected_misses[:5]],
        )

    def test_tuned_raw_logit_baseline_respects_selection_grid_constraints_and_isolation(self):
        doc = shadow_rollout_regret_audit.build_erp_shadow_traces(seed=42, scale=1)
        splits = parse(doc)
        bl = shadow_rollout_regret_audit.run_tuned_raw_logit_shadow_gate(
            splits, doc["prices"], budget=0.0015, min_recall=0.70, min_coverage=0.50, incumbent_model="frontier_erp"
        )
        self.assertTrue(bl["feasible"])
        # Verify selected thresholds lie on the 0.05 grid and satisfy all selection-split constraints.
        self.assertIn(bl["confidence_threshold"], GRID_VALUES)
        self.assertIn(bl["abstain_floor"], GRID_VALUES)
        self.assertLessEqual(bl["selection_mean_cost"], 0.0015)

        unit_rates = advertised_unit_rates(doc["prices"])
        sel_choices = [
            unit_price_raw_logit_choice(r, unit_rates, bl["confidence_threshold"], bl["abstain_floor"])[0]
            for r in splits["selection"]
        ]
        sel_metrics, _ = evaluate(splits["selection"], sel_choices)
        self.assertAlmostEqual(sel_metrics["mean_cost"], bl["selection_mean_cost"], places=7)
        self.assertGreaterEqual(sel_metrics["impossible_recall"], 0.70)
        self.assertGreaterEqual(sel_metrics["coverage"], 0.50)

        # Verify baseline achieves its real tuned optimum (kills mutants replacing tuning with untuned strawman).
        self.assertGreaterEqual(bl["test_metrics"]["routing_accuracy"], 0.75)
        self.assertEqual(bl["confidence_threshold"], 0.85)
        self.assertEqual(bl["abstain_floor"], 0.95)
        self.assertEqual(bl["decision"], "HOLD")

        # Verify no intra-payload aliasing between test_metrics and global_test.
        self.assertIsNot(bl["test_metrics"], bl["global_test"])

        # Verify infeasible constraints return feasible=False cleanly.
        infeas = shadow_rollout_regret_audit.run_tuned_raw_logit_shadow_gate(
            splits, doc["prices"], budget=0.00001, min_recall=0.70, min_coverage=0.50
        )
        self.assertFalse(infeas["feasible"])
        self.assertEqual(infeas["decision"], "HOLD")

        # Empty test split raises ValueError instead of raw TypeError.
        empty_test = dict(splits)
        empty_test["test"] = []
        with self.assertRaises(ValueError):
            shadow_rollout_regret_audit.run_switchcraft_shadow_gate(empty_test)
        with self.assertRaises(ValueError):
            shadow_rollout_regret_audit.run_tuned_raw_logit_shadow_gate(empty_test, doc["prices"])

    def test_every_release_gate_check_independently_triggers_hold(self):
        worst_gate = shadow_rollout_regret_audit.run_use_case(
            seed=42,
            gate_policy={
                "min_routing_accuracy": 0.85,
                "max_solvable_miss_rate": 0.20,
                "max_impossible_call_rate": 0.25,
                "min_cost_savings_pct": 25.0,
                "min_worst_domain_routing_accuracy": 0.95,
            },
        )
        self.assertEqual(worst_gate["metrics"]["decision"], "HOLD")
        self.assertEqual(worst_gate["result"]["failed_checks"], ["min_worst_domain_routing_accuracy"])
        self.assertFalse(worst_gate["result"]["gate_checks"]["min_worst_domain_routing_accuracy"]["passed"])

        strict = shadow_rollout_regret_audit.run_use_case(
            seed=42,
            gate_policy={
                "min_routing_accuracy": 0.99,
                "max_solvable_miss_rate": 0.0,
                "min_cost_savings_pct": 90.0,
            },
        )
        self.assertEqual(strict["metrics"]["decision"], "HOLD")
        self.assertEqual(
            strict["result"]["failed_checks"],
            ["max_solvable_miss_rate", "min_cost_savings_pct", "min_routing_accuracy"],
        )
        for name in strict["result"]["failed_checks"]:
            self.assertFalse(strict["result"]["gate_checks"][name]["passed"])

        doc = shadow_rollout_regret_audit.build_erp_shadow_traces(seed=42, scale=1)
        for rec in doc["records"]:
            if rec["split"] == "test" and all(v[3] == 0 for v in rec["models"].values()):
                rec["models"]["frontier_erp"][0] = 6.0
                break
        imp_gate = shadow_rollout_regret_audit.run_use_case(
            trace_document=doc,
            budget=0.0015,
            min_recall=0.70,
            min_coverage=0.50,
            gate_policy={
                "min_routing_accuracy": 0.50,
                "max_solvable_miss_rate": 0.50,
                "max_impossible_call_rate": 0.0,
                "min_cost_savings_pct": 10.0,
                "min_worst_domain_routing_accuracy": 0.50,
            },
        )
        self.assertGreater(imp_gate["metrics"]["adaptive_impossible_calls"], 0)
        self.assertEqual(imp_gate["metrics"]["decision"], "HOLD")
        self.assertEqual(imp_gate["result"]["failed_checks"], ["max_impossible_call_rate"])
        self.assertFalse(imp_gate["result"]["gate_checks"]["max_impossible_call_rate"]["passed"])

    def test_custom_fixture_auto_defaults_incumbent_without_explicit_none(self):
        fixture_doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
        out = shadow_rollout_regret_audit.run_use_case(
            budget=0.0017,
            min_recall=0.55,
            min_coverage=0.0,
            trace_document=fixture_doc,
        )
        self.assertEqual(out["result"]["incumbent_model"], "expert")
        self.assertTrue(out["metrics"]["online_replay_exact"])
        self.assertTrue(out["metrics"]["accounting_conserved"])


class ValidationIsolationAndDeterminismTests(unittest.TestCase):
    def test_strict_input_validation_rejects_bool_nan_inf_huge_int_empty_duplicate_and_unhashable(self):
        with self.assertRaises(ValueError):
            require_finite_float(10**400, "budget")

        for bad_seed in (True, False, 1.5, "42", None):
            with self.assertRaises(ValueError):
                budget_frontier_planner.run_use_case(seed=bad_seed)
            with self.assertRaises(ValueError):
                pricing_and_drift_recalibration.run_use_case(seed=bad_seed)
            with self.assertRaises(ValueError):
                shadow_rollout_regret_audit.run_use_case(seed=bad_seed)

        for bad_budget in (True, False, -0.001, float("nan"), float("inf"), float("-inf"), 10**400, "0.001"):
            with self.assertRaises(ValueError):
                pricing_and_drift_recalibration.run_use_case(budget=bad_budget)
            with self.assertRaises(ValueError):
                shadow_rollout_regret_audit.run_use_case(budget=bad_budget)

        for bad_budgets in (
            [],
            (x for x in []),
            "0.001",
            {"a": 0.001},
            [0.001, 0.001],
            [True],
            [float("nan")],
            [float("inf")],
            [-0.1],
            [{"unhashable": 1}],
        ):
            with self.assertRaises(ValueError):
                budget_frontier_planner.run_use_case(budgets=bad_budgets)

        for bad_rate in (True, -0.1, 1.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                budget_frontier_planner.run_use_case(min_recall=bad_rate)
            with self.assertRaises(ValueError):
                budget_frontier_planner.run_use_case(min_coverage=bad_rate)

        for bad_incumbent in ("", "   ", " frontier_erp ", "unknown_model", ["frontier_erp"], {"m": 1}):
            with self.assertRaises(ValueError):
                shadow_rollout_regret_audit.run_use_case(incumbent_model=bad_incumbent)

        for bad_policy in (
            "not-a-dict",
            {"unknown_gate": 0.5},
            {1: 0.5, "unknown_key": 0.5},
            {1: 0.5},
            {"min_routing_accuracy": True},
            {"min_routing_accuracy": float("nan")},
            {"min_routing_accuracy": 1.5},
            {"min_cost_savings_pct": float("inf")},
        ):
            with self.assertRaises(ValueError):
                shadow_rollout_regret_audit.run_use_case(gate_policy=bad_policy)

        for bad_doc in (
            "not-a-dict",
            {"prices": {}},
            {"prices": {"a": [1, 2], "b": [2, 3]}, "records": (x for x in [])},
            {"prices": {"a": {1, 2}, "b": [2, 3]}, "records": [{"id": "1", "dataset": "d", "split": "profile", "request": "r", "models": {}}]},
            {"prices": {"a": [1, 2], "b": [2, 3]}, "records": [{"id": "1", "split": "profile"}]},
        ):
            with self.assertRaises(ValueError):
                budget_frontier_planner.run_use_case(trace_document=bad_doc)

        with self.assertRaises(ValueError):
            get_use_case_runner("does_not_exist")
        with self.assertRaises(ValueError):
            get_use_case_runner("   ")

    def test_deep_defensive_copying_prevents_input_and_output_state_leakage(self):
        uc1_doc = budget_frontier_planner.build_support_desk_traces(seed=42)
        uc1_doc_snap = copy.deepcopy(uc1_doc)
        budgets = [0.00028, 0.00110]
        budgets_snap = list(budgets)
        out1_a = budget_frontier_planner.run_use_case(budgets=budgets, trace_document=uc1_doc)
        self.assertEqual(uc1_doc, uc1_doc_snap)
        self.assertEqual(budgets, budgets_snap)

        out1_snap = copy.deepcopy(out1_a)
        out1_a["metrics"]["feasible_tiers"] = -999
        out1_a["result"]["profiled_costs"]["nano_fast"] = 999.0
        out1_a["result"]["tiers"][0]["test_metrics"]["routing_accuracy"] = -1.0
        out1_a["result"]["tiers"][0]["sample_decisions"][0]["probabilities"]["nano_fast"] = -5.0
        out1_b = budget_frontier_planner.run_use_case(budgets=budgets, trace_document=uc1_doc)
        self.assertEqual(out1_b, out1_snap)

        out2_a = pricing_and_drift_recalibration.run_use_case(seed=42)
        out2_snap = copy.deepcopy(out2_a)
        out2_a["result"]["policies_on_post_shift"]["full_recalibration"]["test_metrics"]["routing_accuracy"] = -1.0
        out2_a["result"]["deployed_calibration"]["platt"][0]["weights"][0] = 9999.0
        out2_b = pricing_and_drift_recalibration.run_use_case(seed=42)
        self.assertEqual(out2_b, out2_snap)

        policy_in = {"min_routing_accuracy": 0.85}
        policy_snap = copy.deepcopy(policy_in)
        out3_a = shadow_rollout_regret_audit.run_use_case(seed=42, gate_policy=policy_in)
        self.assertEqual(policy_in, policy_snap)
        out3_snap = copy.deepcopy(out3_a)
        out3_a["result"]["domain_slices"]["inventory_sql"]["adaptive"]["count"] = -1
        out3_a["result"]["gate_checks"]["min_routing_accuracy"]["passed"] = False
        out3_b = shadow_rollout_regret_audit.run_use_case(seed=42, gate_policy=policy_in)
        self.assertEqual(out3_b, out3_snap)

        shared_probs = {"a": 0.9, "b": 0.2}
        dec = Decision("a", "lowest-cost", shared_probs, 0.1, 0.0005)
        cloned = clone_decision(dec)
        shared_probs["a"] = 0.0
        self.assertEqual(cloned["probabilities"]["a"], 0.9)

    def test_multi_seed_invariants_and_pythonhashseed_determinism(self):
        for seed in (1, 7, 42):
            r1 = budget_frontier_planner.run_use_case(seed=seed)["metrics"]
            r2 = pricing_and_drift_recalibration.run_use_case(seed=seed)["metrics"]
            r3 = shadow_rollout_regret_audit.run_use_case(seed=seed)["metrics"]
            self.assertGreaterEqual(r1["feasible_tiers"], 3)
            self.assertEqual(r1["infeasible_tiers"], 1)
            self.assertGreater(r1["mean_cost_savings_vs_baseline_pct"], 5.0)
            self.assertGreaterEqual(r2["recalibrated_routing_accuracy"], 0.90)
            self.assertGreaterEqual(r2["routing_accuracy_gain_vs_stale"], 0.50)
            self.assertEqual(r3["decision"], "PROMOTE")
            self.assertGreaterEqual(r3["routing_accuracy_gain_vs_baseline"], 0.0)

        p1 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json"],
            cwd=str(REPO_ROOT),
            env=_clean_env({"PYTHONHASHSEED": "1"}),
            capture_output=True,
            text=True,
            check=True,
        )
        p2 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json"],
            cwd=str(REPO_ROOT),
            env=_clean_env({"PYTHONHASHSEED": "42"}),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(p1.stdout, p2.stdout)
        parsed = json.loads(p1.stdout)
        self.assertEqual([u["slug"] for u in parsed["use_cases"]], [e["slug"] for e in USE_CASE_REGISTRY])


class CLIsAndBenchmarkHarnessTests(unittest.TestCase):
    def test_use_cases_cli_ascii_and_single_selection(self):
        self.assertEqual(len(list_use_cases()), 3)
        text_proc = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases"],
            cwd=str(REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            check=True,
        )
        text_proc.stdout.encode("cp437", errors="strict")
        for entry in USE_CASE_REGISTRY:
            self.assertIn(entry["slug"], text_proc.stdout)

        only_proc = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--only", "budget_frontier_planner", "--json"],
            cwd=str(REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            check=True,
        )
        only_data = json.loads(only_proc.stdout)
        self.assertEqual(len(only_data["use_cases"]), 1)
        self.assertEqual(only_data["use_cases"][0]["slug"], "budget_frontier_planner")
        self.assertEqual(
            only_data["use_cases"][0],
            run_all_use_cases(seed=42, only="budget_frontier_planner")["use_cases"][0],
        )

    def test_benchmark_cli_schema_timings_determinism_and_seed1_resilience(self):
        proc_a = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "2", "--warmup", "0", "--seed", "42", "--json"],
            cwd=str(REPO_ROOT),
            env=_clean_env({"PYTHONHASHSEED": "1"}),
            capture_output=True,
            text=True,
            check=True,
        )
        proc_b = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "1", "--warmup", "0", "--seed", "42", "--json"],
            cwd=str(REPO_ROOT),
            env=_clean_env({"PYTHONHASHSEED": "42"}),
            capture_output=True,
            text=True,
            check=True,
        )
        data_a = json.loads(proc_a.stdout)
        data_b = json.loads(proc_b.stdout)
        self.assertTrue(data_a["environment"]["setup_excluded_from_timing"])
        self.assertTrue(data_a["environment"]["tracemalloc_isolated"])
        self.assertTrue(data_a["environment"]["gc_collected_before_tracemalloc"])
        expected_slugs = [e["slug"] for e in USE_CASE_REGISTRY]
        self.assertEqual([b["slug"] for b in data_a["benchmarks"]], expected_slugs)

        for entry_a, entry_b in zip(data_a["benchmarks"], data_b["benchmarks"], strict=True):
            self.assertEqual(entry_a["runs"], 2)
            self.assertEqual(entry_b["scaling"][1]["runs"], 1)
            for metric_name in ("mean_ms", "p50_ms", "p95_ms", "ops_per_sec", "peak_memory_kb"):
                val = entry_a[metric_name]
                self.assertIsInstance(val, (int, float))
                self.assertTrue(math.isfinite(val))
                self.assertGreater(val, 0.0)
            self.assertGreaterEqual(entry_a["p95_ms"], entry_a["p50_ms"])
            self.assertGreater(entry_a["baseline"]["mean_ms"], 0.0)
            self.assertGreaterEqual(entry_a["baseline"]["p95_ms"], entry_a["baseline"]["p50_ms"])
            self.assertGreater(entry_a["baseline"]["peak_memory_kb"], 0.0)
            self.assertEqual(len(entry_a["scaling"]), 2)
            self.assertGreater(entry_a["scaling"][1]["total_records"], entry_a["scaling"][0]["total_records"])
            self.assertEqual(entry_a["quality_metrics"], entry_b["quality_metrics"])

        uc2_q = next(b for b in data_a["benchmarks"] if b["slug"] == "pricing_and_drift_recalibration")["quality_metrics"]
        self.assertIsNotNone(uc2_q["stale_mean_cost_usd"])
        self.assertIsNotNone(uc2_q["reprofile_only_mean_cost_usd"])
        self.assertIsNotNone(uc2_q["recalibrated_mean_cost_usd"])

        uc3_b = next(b for b in data_a["benchmarks"] if b["slug"] == "shadow_rollout_regret_audit")
        self.assertEqual(uc3_b["baseline"]["name"], "tuned_raw_logit_shadow_gate")
        self.assertEqual(uc3_b["quality_metrics"]["release_decision"], "PROMOTE")
        self.assertEqual(uc3_b["quality_metrics"]["baseline_decision"], "HOLD")
        self.assertGreaterEqual(uc3_b["quality_metrics"]["baseline_routing_accuracy"], 0.75)
        self.assertGreater(uc3_b["quality_metrics"]["routing_accuracy_gain_vs_baseline"], 0.10)

        proc_s1 = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "1", "--warmup", "0", "--seed", "1", "--json"],
            cwd=str(REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            check=True,
        )
        data_s1 = json.loads(proc_s1.stdout)
        drift_entry = next(b for b in data_s1["benchmarks"] if b["slug"] == "pricing_and_drift_recalibration")
        self.assertFalse(drift_entry["quality_metrics"]["reprofile_only_feasible"])
        self.assertIsNone(drift_entry["quality_metrics"]["reprofile_only_routing_accuracy"])
        self.assertIsNone(drift_entry["quality_metrics"]["reprofile_only_mean_cost_usd"])
        self.assertGreaterEqual(drift_entry["quality_metrics"]["full_recalibration_routing_accuracy"], 0.90)

        # Text renderer must be strictly cp437 / ASCII safe and align primary & baseline numeric columns.
        rendered = render_bench_text(data_a)
        rendered.encode("cp437", errors="strict")
        table_lines = [line for line in rendered.splitlines() if not line.startswith(("Offline", "=", "-", "  scaling"))]
        header_len = len(table_lines[0])
        for row_line in table_lines[1:]:
            self.assertEqual(len(row_line), header_len)

    def test_benchmark_rejects_invalid_arguments(self):
        for bad_kwargs in (
            {"runs": 0},
            {"runs": True},
            {"seed": False},
            {"warmup": -1},
            {"scale_factor": 1},
        ):
            with self.assertRaises(ValueError):
                run_benchmarks(**bad_kwargs)

        bad_cli = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "0"],
            cwd=str(REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad_cli.returncode, 0)


if __name__ == "__main__":
    unittest.main()
