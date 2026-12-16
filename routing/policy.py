"""Model-independent dispatch policy and exhaustive constrained tuning."""
from dataclasses import asdict, dataclass
from itertools import product
from math import fsum, isfinite
from .calibrate import calibrate
from .metrics import evaluate


@dataclass(frozen=True)
class Decision:
    model: str | None
    reason: str
    probabilities: dict[str, float]
    no_solution: float
    profiled_cost: float


def profile(rows):
    if not rows or any(row.split != "profile" for row in rows):
        raise ValueError("estimate prices only on profile rows")
    return {name: fsum(row.costs[name] for row in rows) / len(rows)
            for name in sorted(rows[0].costs)}


def route(p, no_solution, costs, reliability, abstain):
    """Independent of test labels, realized tokens and post-dispatch outcomes."""
    if not p or p.keys() != costs.keys():
        raise ValueError("expected matching model names")
    if any(not 0 <= value <= 1 for value in (*p.values(), no_solution,
                                               reliability, abstain)):
        raise ValueError("probabilities and thresholds must lie in [0,1]")
    if any(c < 0 or not isfinite(c) for c in costs.values()):
        raise ValueError("invalid model price")
    if no_solution >= abstain:
        return Decision(None, "abstain", p, no_solution, 0.0)
    eligible = [m for m in p if p[m] >= reliability]
    if eligible:
        name = min(eligible, key=lambda m: (costs[m], -p[m], m))
        reason = "lowest-cost"
    else:
        name = min(p, key=lambda m: (-p[m], costs[m], m))
        reason = "fallback"
    return Decision(name, reason, p, no_solution, costs[name])


def tune(rows, calibration, costs, budget=0.0017, min_recall=0.55, min_coverage=0.0):
    if not isfinite(budget) or budget < 0 or not 0 <= min_recall <= 1:
        raise ValueError("invalid budget or minimum recall")
    if not 0 <= min_coverage <= 1:
        raise ValueError("invalid minimum coverage")
    if any(r.split != "selection" for r in rows):
        raise ValueError("tune only on selection rows")
    if not any(r.decisive for r in rows) or not any(r.impossible for r in rows):
        raise ValueError("selection needs both decisive and impossible requests")

    predictions = [calibration.predict(row.logits) for row in rows]
    best_key, best = None, None
    # Ascending integer pairs provide a reproducible final tie break.
    for a, b in product(range(21), repeat=2):
        thresholds = a / 20, b / 20
        choices = [route(p, failure, costs, *thresholds) for p, failure in predictions]
        price = fsum(d.profiled_cost for d in choices) / len(rows)
        if price > budget:
            continue
        metrics, _ = evaluate(rows, (d.model for d in choices))
        if metrics["impossible_recall"] < min_recall or metrics["coverage"] < min_coverage:
            continue
        key = (metrics["decisive_accuracy"], metrics["routing_accuracy"],
               metrics["answer_accuracy"], -price)
        if best_key is None or key > best_key:
            best_key = key
            best = {"reliability": thresholds[0], "abstain": thresholds[1],
                    "mean_profiled_cost": price, "metrics": metrics}
    if best is None:
        raise ValueError("no feasible threshold pair")
    return best


def experiment(splits, budget=0.0017, min_recall=0.55, min_coverage=0.0):
    prices = profile(splits["profile"])
    cal = calibrate(splits["calibration"])
    selection = tune(splits["selection"], cal, prices, budget, min_recall, min_coverage)
    rows = splits["test"]
    decisions = [route(*cal.predict(r.logits), prices, selection["reliability"],
                       selection["abstain"]) for r in rows]
    summary, audit = evaluate(rows, (d.model for d in decisions))
    for entry, decision in zip(audit, decisions):
        entry.update(asdict(decision))
    baselines = {name: evaluate(rows, [name] * len(rows))[0] for name in prices}
    return {"profile": prices, "calibration": cal.to_dict(), "selection": selection,
            "test": summary, "fixed_models": baselines, "audit": audit}
