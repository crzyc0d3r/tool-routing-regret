"""CLI runner for practical tool-routing use cases."""

from __future__ import annotations

import argparse
import json
from typing import Any

from . import USE_CASE_REGISTRY, run_all_use_cases


def _format_metric(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.6f}" if abs(value) < 0.01 and value != 0 else f"{value:.4f}"
    return str(value)


def render_text(payload: dict[str, Any]) -> str:
    """Format ASCII-safe summary tables for terminal output."""
    lines: list[str] = ["Practical Tool-Routing Use Cases"]
    lines.append("=" * 68)
    for entry in payload["use_cases"]:
        lines.append(f"\n[{entry['slug']}] {entry['title']}")
        lines.append(f"  {entry['summary']}")
        lines.append("  Key metrics:")
        for key, value in entry["metrics"].items():
            lines.append(f"    - {key}: {_format_metric(value)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    slugs = [entry["slug"] for entry in USE_CASE_REGISTRY]
    parser = argparse.ArgumentParser(description="Run practical tool-routing use cases offline.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--only", choices=slugs, default=None, help="Run a single use case by slug")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args(argv)
    try:
        payload = run_all_use_cases(seed=args.seed, only=args.only)
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(render_text(payload))


if __name__ == "__main__":
    main()
