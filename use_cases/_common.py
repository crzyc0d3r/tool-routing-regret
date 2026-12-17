"""Shared validation, defensive copying, and baseline helpers for practical use cases."""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
import math
from typing import Any

from routing.calibrate import sigmoid
from routing.data import Row, parse
from routing.metrics import evaluate
from routing.policy import Decision


def require_int(
    value: Any,
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Validate an integer parameter while rejecting booleans and floats."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return value


def require_finite_float(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    """Validate a finite numeric parameter while rejecting booleans, NaN, and Inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return result


def require_nonempty_str(value: Any, name: str, *, strict_whitespace: bool = False) -> str:
    """Validate a non-empty string identifier."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} must be a non-empty string")
    if strict_whitespace and stripped != value:
        raise ValueError(f"{name} must not have leading or trailing whitespace")
    return stripped


def require_nonempty_splits(
    splits: Any,
    required: tuple[str, ...] = ("profile", "calibration", "selection", "test"),
    name: str = "splits",
) -> None:
    """Validate that `splits` is a mapping containing non-empty collections for required splits."""
    if not isinstance(splits, Mapping):
        raise ValueError(f"{name} must be a mapping of split names to rows")
    for split_name in required:
        if split_name not in splits:
            raise ValueError(f"{name} missing required split {split_name!r}")
        rows = splits[split_name]
        if not isinstance(rows, (list, tuple)) or not rows:
            raise ValueError(f"{name}[{split_name!r}] must be a non-empty list or tuple of rows")


def materialize_sequence(values: Any, name: str) -> list[Any]:
    """Materialize a non-empty iterable (including generators) while rejecting strings and mappings."""
    if isinstance(values, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{name} must be a sequence or iterable of items, not {type(values).__name__}")
    if not isinstance(values, Iterable):
        raise ValueError(f"{name} must be iterable")
    items = list(values)
    if not items:
        raise ValueError(f"{name} must not be empty")
    return items


def sanitize_trace_document(document: Any, name: str = "trace_document") -> dict[str, Any]:
    """Defensively materialize and deep-copy a trace document before parsing."""
    if not isinstance(document, Mapping):
        raise ValueError(f"{name} must be a mapping with 'prices' and 'records'")
    if "prices" not in document or "records" not in document:
        raise ValueError(f"{name} must contain 'prices' and 'records'")

    raw_prices = document["prices"]
    if not isinstance(raw_prices, Mapping):
        raise ValueError(f"{name}['prices'] must be a mapping")
    prices_copy: dict[str, Any] = {}
    for model_name, pair in raw_prices.items():
        if isinstance(pair, (str, bytes, bytearray, Mapping, set, frozenset)):
            raise ValueError(f"{name}['prices'][{model_name!r}] must be a two-element rate list")
        if isinstance(pair, list):
            prices_copy[model_name] = copy.deepcopy(pair)
        elif isinstance(pair, Iterable):
            prices_copy[model_name] = copy.deepcopy(list(pair))
        else:
            raise ValueError(f"{name}['prices'][{model_name!r}] must be a two-element rate list")

    raw_records = materialize_sequence(document["records"], f"{name}['records']")
    records_copy: list[dict[str, Any]] = []
    required_record_keys = ("id", "dataset", "split", "request", "models")
    for idx, rec in enumerate(raw_records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"{name}['records'][{idx}] must be a mapping")
        missing_keys = [k for k in required_record_keys if k not in rec]
        if missing_keys:
            raise ValueError(f"{name}['records'][{idx}] missing required keys: {missing_keys}")
        rec_dict = dict(rec)
        models_val = rec_dict.get("models")
        if not isinstance(models_val, Mapping):
            raise ValueError(f"{name}['records'][{idx}]['models'] must be a mapping")
        models_copy: dict[str, Any] = {}
        for m_name, m_entry in models_val.items():
            if isinstance(m_entry, (str, bytes, bytearray, Mapping, set, frozenset)) or not isinstance(m_entry, Iterable):
                raise ValueError(f"{name}['records'][{idx}]['models'][{m_name!r}] must be a 4-item measurement")
            m_list = list(m_entry)
            if len(m_list) != 4:
                raise ValueError(f"{name}['records'][{idx}]['models'][{m_name!r}] must have 4 elements")
            models_copy[m_name] = copy.deepcopy(m_list)
        rec_dict["models"] = models_copy
        records_copy.append(copy.deepcopy(rec_dict))

    return {"prices": prices_copy, "records": records_copy}


def parse_trace_document(document: Any, name: str = "trace_document") -> tuple[dict[str, Any], dict[str, list[Row]]]:
    """Validate, deep-copy, and parse a trace document using routing.data.parse."""
    clean_doc = sanitize_trace_document(document, name=name)
    splits = parse(clean_doc)
    return clean_doc, splits


def clone_decision(decision: Decision) -> dict[str, Any]:
    """Convert a Decision into a freshly copied dict without aliasing probabilities."""
    return {
        "model": decision.model,
        "reason": decision.reason,
        "probabilities": {k: float(v) for k, v in sorted(decision.probabilities.items())},
        "no_solution": float(decision.no_solution),
        "profiled_cost": float(decision.profiled_cost),
    }


def advertised_unit_rates(prices: Mapping[str, list[float | int]]) -> dict[str, float]:
    """Compute a simple advertised $/1M rate proxy (equal-weighted input + output rates)."""
    return {
        name: round((float(pair[0]) + float(pair[1])) / 2.0, 9)
        for name, pair in sorted(prices.items())
    }


def unit_price_raw_logit_choice(
    row: Row,
    unit_rates: Mapping[str, float],
    confidence_threshold: float,
    abstain_floor: float,
) -> tuple[str | None, str, float]:
    """Heuristic dispatcher using uncalibrated sigmoid(logit) and advertised $/1M rates.

    Returns (chosen_model_or_none, reason, unit_rate_proxy_cost).
    """
    raw_probs = {name: sigmoid(row.logits[name]) for name in sorted(row.logits)}
    max_prob = max(raw_probs.values())
    if max_prob < abstain_floor:
        return None, "abstain-raw", 0.0
    eligible = [m for m, prob in raw_probs.items() if prob >= confidence_threshold]
    if eligible:
        chosen = min(eligible, key=lambda m: (unit_rates[m], -raw_probs[m], m))
        return chosen, "unit-rate-cheapest", float(unit_rates[chosen])
    chosen = min(raw_probs, key=lambda m: (-raw_probs[m], unit_rates[m], m))
    return chosen, "raw-fallback", float(unit_rates[chosen])


def evaluate_choices_copy(rows: list[Row], choices: Iterable[str | None]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run routing.metrics.evaluate and return freshly deep-copied summary and audit structures."""
    summary, audit = evaluate(rows, list(choices))
    return copy.deepcopy(summary), copy.deepcopy(audit)


_EXACT_FLOAT_KEYS: frozenset[str] = frozenset(
    {
        "calibration",
        "deployed_calibration",
        "recalibrated_model",
        "profile",
        "profiled_costs",
        "pre_shift_profile",
        "post_shift_profile",
    }
)


def _normalize_json_value(value: Any, digits: int, context_key: str, *, preserve_precision: bool = False) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite metric value for {context_key!r}")
        return value if preserve_precision else round(value, digits)
    if isinstance(value, dict):
        return {
            k: _normalize_json_value(
                v,
                digits,
                str(k),
                preserve_precision=preserve_precision or (str(k) in _EXACT_FLOAT_KEYS),
            )
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _normalize_json_value(item, digits, context_key, preserve_precision=preserve_precision)
            for item in value
        ]
    return copy.deepcopy(value)


def round_metrics(data: dict[str, Any], digits: int = 7) -> dict[str, Any]:
    """Return a JSON-native deep copy with finite floats rounded except exact model/profile artifacts."""
    return {
        key: _normalize_json_value(
            value,
            digits,
            str(key),
            preserve_precision=(str(key) in _EXACT_FLOAT_KEYS),
        )
        for key, value in data.items()
    }


__all__ = [
    "advertised_unit_rates",
    "clone_decision",
    "evaluate_choices_copy",
    "materialize_sequence",
    "parse_trace_document",
    "require_finite_float",
    "require_int",
    "require_nonempty_splits",
    "require_nonempty_str",
    "round_metrics",
    "sanitize_trace_document",
    "unit_price_raw_logit_choice",
]
