"""Read data-only experiment records and keep observations separate from labels."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

FIXTURE = Path(__file__).with_name("traces.json")
SPLITS = ("profile", "calibration", "selection", "test")


@dataclass(frozen=True)
class Row:
    id: str
    dataset: str
    split: str
    request: str
    logits: dict[str, float]
    correct: dict[str, int]
    costs: dict[str, float]

    @property
    def impossible(self):
        return not any(self.correct.values())

    @property
    def decisive(self):
        return not self.impossible and not all(self.correct.values())


def _object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key!r}")
        obj[key] = value
    return obj


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return value


def _nonempty(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("empty or invalid identifier or request")
    return value.strip()


def parse(document):
    """Validate once before splitting. Prices are dollars per million tokens."""
    prices = document["prices"]
    if not isinstance(prices, dict) or len(prices) < 2:
        raise ValueError("at least two candidate models are required")
    for name, pair in prices.items():
        if _nonempty(name) != name or not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("expected model name and input/output rates")
        if any(_number(price) < 0 for price in pair):
            raise ValueError("negative rate")

    result = {split: [] for split in SPLITS}
    seen_ids, fingerprints = set(), {}
    for item in document["records"]:
        uid = _nonempty(item["id"])
        dataset = _nonempty(item["dataset"])
        split = item["split"]
        request = _nonempty(item["request"])
        if uid in seen_ids or split not in SPLITS:
            raise ValueError(f"duplicate ID or unknown split at {uid}")
        seen_ids.add(uid)
        key = " ".join(request.casefold().split())
        if fingerprints.setdefault(key, split) != split:
            raise ValueError(f"request shared across splits at {uid}")

        models = item["models"]
        if not isinstance(models, dict) or models.keys() != prices.keys():
            raise ValueError(f"model names do not match prices at {uid}")
        logits, labels, costs = {}, {}, {}
        for name in sorted(models):
            logit, tokens_in, tokens_out, label = models[name]
            if any(type(t) is not int or t < 0 for t in (tokens_in, tokens_out)):
                raise ValueError(f"invalid token count at {uid}/{name}")
            if type(label) is not int or label not in (0, 1):
                raise ValueError(f"invalid label at {uid}/{name}")
            logits[name] = _number(logit)
            labels[name] = label
            rate_in, rate_out = prices[name]
            costs[name] = _number((tokens_in * rate_in + tokens_out * rate_out) / 1_000_000)
        result[split].append(Row(uid, dataset, split, request, logits, labels, costs))
    if not all(result.values()):
        raise ValueError("every split must have records")
    return result


def load(path=FIXTURE):
    return parse(json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_object))
