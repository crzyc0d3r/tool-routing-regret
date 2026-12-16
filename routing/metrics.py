"""Scores use observed outcomes only after a dispatch decision has been made."""
from math import fsum


def evaluate(rows, choices):
    """A choice is a model name or None. Missing denominators produce JSON null."""
    audit = []
    for row, chosen in zip(rows, choices, strict=True):
        correct = chosen is not None and row.correct[chosen] == 1
        eligible = [m for m, label in row.correct.items() if label]
        oracle = min(eligible, key=lambda m: (row.costs[m], m), default=None)
        cost = row.costs.get(chosen, 0.0)
        best = row.costs.get(oracle, 0.0)
        caught = row.impossible and chosen is None
        audit.append({
            "id": row.id, "model": chosen, "cost": cost, "oracle": oracle,
            "oracle_cost": best, "regret": cost - best if correct else None,
            "solvable_miss": not row.impossible and not correct,
            "correct": correct, "routing_correct": correct or caught,
            "decisive": row.decisive, "impossible": row.impossible,
        })

    def mean(sequence):
        values = list(sequence)
        return fsum(values) / len(values) if values else None

    summary = {
        "count": len(audit),
        "answer_accuracy": mean(x["correct"] for x in audit),
        "routing_accuracy": mean(x["routing_correct"] for x in audit),
        "decisive_accuracy": mean(x["correct"] for x in audit if x["decisive"]),
        "coverage": mean(x["model"] is not None for x in audit),
        "impossible_recall": mean(x["model"] is None for x in audit if x["impossible"]),
        "mean_cost": mean(x["cost"] for x in audit),
        "mean_oracle_cost": mean(x["oracle_cost"] for x in audit),
        "mean_correct_regret": mean(x["regret"] for x in audit if x["correct"]),
        "solvable_misses": sum(x["solvable_miss"] for x in audit),
        "impossible_calls": sum(x["impossible"] and x["model"] is not None for x in audit),
    }
    return summary, audit
