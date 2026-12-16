"""Deterministic Platt scaling and a joint model of total failure."""
from dataclasses import asdict, dataclass
from math import exp, fsum, isfinite, log


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + exp(-z))
    ez = exp(z)
    return ez / (1.0 + ez)


@dataclass(frozen=True)
class Logistic:
    weights: tuple[float, ...]
    bias: float

    def predict(self, features):
        dot = fsum(w*x for w, x in zip(self.weights, features, strict=True))
        return sigmoid(self.bias + dot)


def fit_binary(features, labels, *, l2=0.01, rounds=800, tol=1e-8):
    """Minimize mean binary cross entropy plus L2/2 on slopes only."""
    if not features or len(features) != len(labels):
        raise ValueError("expected paired features and binary labels")
    dimension = len(features[0])
    if not dimension or any(len(x) != dimension or not all(map(isfinite, x))
                            for x in features):
        raise ValueError("inconsistent feature dimensions or nonfinite values")
    if any(y not in (0, 1) for y in labels) or l2 < 0 or rounds < 1 or tol < 0:
        raise ValueError("invalid targets or solver settings")
    n, positives = len(labels), sum(labels)
    model = Logistic((0.0,) * dimension, log((positives+1)/(n-positives+1)))
    if positives in (0, n):
        return model

    # Each logistic Hessian multiplier is bounded by 1/4. Include the intercept.
    max_norm_squared = max(fsum(v*v for v in row) for row in features)
    step = 1 / (l2 + 0.25 * (1 + max_norm_squared))
    columns = tuple(zip(*features))
    for _ in range(rounds):
        errors = [model.predict(row) - y for row, y in zip(features, labels)]
        grad_bias = fsum(errors) / n
        gradients = tuple(
            l2 * weight + fsum(x*e for x, e in zip(column, errors)) / n
            for column, weight in zip(columns, model.weights)
        )
        if max(map(abs, (grad_bias, *gradients))) <= tol:
            break
        model = Logistic(tuple(w - step*g for w, g in zip(model.weights, gradients)),
                         model.bias - step*grad_bias)
    return model


@dataclass(frozen=True)
class Calibration:
    names: tuple[str, ...]
    platt: tuple[Logistic, ...]
    abstention: Logistic

    def predict(self, logits):
        if set(logits) != set(self.names):
            raise ValueError("logit vector does not match calibrated models")
        p = {m: fit.predict((logits[m],)) for m, fit in zip(self.names, self.platt)}
        return p, self.abstention.predict(tuple(p.values()))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        def unpack(model):
            return Logistic(tuple(model["weights"]), model["bias"])
        return cls(tuple(data["names"]), tuple(map(unpack, data["platt"])),
                   unpack(data["abstention"]))


def calibrate(rows):
    if not rows or any(row.split != "calibration" for row in rows):
        raise ValueError("fit only on calibration rows")
    names = tuple(sorted(rows[0].logits))
    platt = tuple(fit_binary([(r.logits[name],) for r in rows],
                             [r.correct[name] for r in rows]) for name in names)
    vectors = [tuple(fit.predict((row.logits[m],)) for m, fit in zip(names, platt))
               for row in rows]
    head = fit_binary(vectors, [int(r.impossible) for r in rows])
    return Calibration(names, platt, head)
