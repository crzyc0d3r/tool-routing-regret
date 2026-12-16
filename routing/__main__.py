"""Run a complete local routing experiment."""
import argparse
import json
from .data import FIXTURE, load
from .policy import experiment


def render(result):
    policy = result["selection"]
    print(f"Selected R={policy['reliability']:.2f} A={policy['abstain']:.2f} "
          f"with mean profiled cost ${policy['mean_profiled_cost']:.7f}")
    print("\nTest results in USD per request")
    print("Method         Answer   Routing  Decisive  Coverage   Caught    Mean cost  Misses")
    for name, stats in [("Adaptive", result["test"]), *result["fixed_models"].items()]:
        fields = ["answer_accuracy", "routing_accuracy", "decisive_accuracy",
                  "coverage", "impossible_recall"]
        scores = ["-" if stats[k] is None else f"{stats[k]:.1%}" for k in fields]
        print(f"{name:<12}" + "".join(f"{x:>9}" for x in scores)
              + f"  {stats['mean_cost']:11.7f}  {stats['solvable_misses']:6}")
    print("\nRequest     Decision      Model         Actual      Oracle      Regret  Miss")
    for row in result["audit"]:
        regret = "-" if row["regret"] is None else f"{row['regret']:.7f}"
        print(f"{row['id']:<12}{row['reason']:<14}{row['model'] or '-':<10}"
              f"{row['cost']:12.7f}{row['oracle_cost']:12.7f}{regret:>12}"
              f"  {'yes' if row['solvable_miss'] else '-'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", default=FIXTURE, help="path to input JSON")
    parser.add_argument("--budget", type=float, default=0.0017)
    parser.add_argument("--min-recall", type=float, default=0.55)
    parser.add_argument("--min-coverage", type=float, default=0.0,
                        help="optional minimum fraction dispatched during selection")
    parser.add_argument("--json", action="store_true", help="print full audit as JSON")
    args = parser.parse_args()
    try:
        result = experiment(load(args.traces), args.budget, args.min_recall, args.min_coverage)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        render(result)


if __name__ == "__main__":
    main()
