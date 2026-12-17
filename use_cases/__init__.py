"""Practical operational use cases for calibrated, cost-constrained tool routing."""

from __future__ import annotations

import copy
from typing import Any, Callable

from . import budget_frontier_planner, pricing_and_drift_recalibration, shadow_rollout_regret_audit
from ._common import require_int

USE_CASE_REGISTRY: tuple[dict[str, Any], ...] = (
    {
        "slug": budget_frontier_planner.SLUG,
        "title": budget_frontier_planner.TITLE,
        "summary": budget_frontier_planner.SUMMARY,
        "module": f"use_cases/{budget_frontier_planner.SLUG}.py",
        "runner": budget_frontier_planner.run_use_case,
    },
    {
        "slug": pricing_and_drift_recalibration.SLUG,
        "title": pricing_and_drift_recalibration.TITLE,
        "summary": pricing_and_drift_recalibration.SUMMARY,
        "module": f"use_cases/{pricing_and_drift_recalibration.SLUG}.py",
        "runner": pricing_and_drift_recalibration.run_use_case,
    },
    {
        "slug": shadow_rollout_regret_audit.SLUG,
        "title": shadow_rollout_regret_audit.TITLE,
        "summary": shadow_rollout_regret_audit.SUMMARY,
        "module": f"use_cases/{shadow_rollout_regret_audit.SLUG}.py",
        "runner": shadow_rollout_regret_audit.run_use_case,
    },
)


def list_use_cases() -> list[dict[str, str]]:
    """Return a fresh list of metadata records for all registered practical use cases."""
    return [
        {
            "slug": entry["slug"],
            "title": entry["title"],
            "summary": entry["summary"],
            "module": entry["module"],
        }
        for entry in USE_CASE_REGISTRY
    ]


def get_use_case_runner(slug: str) -> Callable[..., dict[str, Any]]:
    """Look up a use-case runner by slug."""
    if not isinstance(slug, str) or not slug.strip():
        raise ValueError("slug must be a non-empty string")
    for entry in USE_CASE_REGISTRY:
        if entry["slug"] == slug:
            return entry["runner"]
    valid = ", ".join(entry["slug"] for entry in USE_CASE_REGISTRY)
    raise ValueError(f"unknown use case {slug!r}; choose from: {valid}")


def run_all_use_cases(*, seed: int = 42, only: str | None = None) -> dict[str, Any]:
    """Execute all (or one selected) practical use cases and return a deep-copied payload."""
    seed = require_int(seed, "seed")
    if only is not None:
        runner = get_use_case_runner(only)
        outputs = [runner(seed=seed)]
    else:
        outputs = [entry["runner"](seed=seed) for entry in USE_CASE_REGISTRY]
    return copy.deepcopy({"use_cases": outputs})


__all__ = [
    "USE_CASE_REGISTRY",
    "budget_frontier_planner",
    "get_use_case_runner",
    "list_use_cases",
    "pricing_and_drift_recalibration",
    "run_all_use_cases",
    "shadow_rollout_regret_audit",
]
