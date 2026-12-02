"""Binary score temperature scaling and calibration metrics."""

from __future__ import annotations

import math
from collections import Counter
from typing import Iterable


def _clip_probability(value: float, eps: float = 1e-12) -> float:
    return min(1.0 - eps, max(eps, float(value)))


def _logit(probability: float) -> float:
    p = _clip_probability(probability)
    return math.log(p) - math.log1p(-p)


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value) if value < 746 else 0.0
        return 1.0 / (1.0 + z)
    z = math.exp(value) if value > -746 else 0.0
    return z / (1.0 + z)


def apply_temperature(probability: float, temperature: float | None) -> float:
    """Apply sigmoid(logit(p)/T); `None` denotes the beta=0, T→∞ boundary."""
    if temperature is None or math.isinf(temperature):
        return 0.5
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("temperature must be positive and finite, or None at the boundary")
    return _sigmoid(_logit(probability) / temperature)


def binary_nll(probabilities: Iterable[float], labels: Iterable[int]) -> float:
    pairs = list(zip(probabilities, labels))
    if not pairs:
        return 0.0
    losses = []
    for probability, label in pairs:
        p = _clip_probability(probability)
        if int(label) not in (0, 1):
            raise ValueError("labels must be binary")
        losses.append(-(int(label) * math.log(p) + (1 - int(label)) * math.log1p(-p)))
    return sum(losses) / len(losses)


def fit_temperature(probabilities: Iterable[float], labels: Iterable[int]) -> dict:
    """Fit T by minimizing binary NLL via a convex 1-D solve in beta=1/T.

    Beta is constrained only by its mathematical domain (beta >= 0). The bracket
    expands until the derivative changes sign; there is no selected T grid/range.
    """
    pairs = [(float(p), int(y)) for p, y in zip(probabilities, labels)]
    if not pairs:
        return {"temperature": 1.0, "inverse_temperature": 1.0, "status": "no_samples", "n": 0}
    if any(y not in (0, 1) for _, y in pairs):
        raise ValueError("labels must be binary")

    logits = [_logit(p) for p, _ in pairs]
    targets = [y for _, y in pairs]
    n = len(pairs)

    def derivative(beta: float) -> float:
        return sum((_sigmoid(beta * z) - y) * z for z, y in zip(logits, targets)) / n

    before = binary_nll((p for p, _ in pairs), targets)
    at_zero = derivative(0.0)
    if at_zero >= 0:
        return {
            "temperature": None,
            "inverse_temperature": 0.0,
            "status": "boundary_temperature_infinity",
            "n": n,
            "n_positive": sum(targets),
            "n_negative": n - sum(targets),
            "nll_before": before,
            "nll_after": binary_nll([0.5] * n, targets),
        }

    low, high = 0.0, 1.0
    while derivative(high) < 0 and math.isfinite(high * 2.0):
        high *= 2.0
    if derivative(high) < 0:
        # Perfect separation has an infimum at beta→∞. Report the numerical
        # boundary reached by floating point instead of inventing a T cap.
        beta = high
        status = "boundary_temperature_zero"
    else:
        for _ in range(120):
            mid = (low + high) / 2.0
            if derivative(mid) < 0:
                low = mid
            else:
                high = mid
        beta = (low + high) / 2.0
        status = "fitted"
    temperature = 1.0 / beta if beta > 0 else None
    after = binary_nll([_sigmoid(beta * z) for z in logits], targets)
    return {
        "temperature": temperature,
        "inverse_temperature": beta,
        "status": status,
        "n": n,
        "n_positive": sum(targets),
        "n_negative": n - sum(targets),
        "nll_before": before,
        "nll_after": after,
    }


def calibration_metrics(probabilities: Iterable[float], labels: Iterable[int], bins: int = 10) -> dict:
    pairs = [(float(p), int(y)) for p, y in zip(probabilities, labels)]
    if not pairs:
        return {"n": 0, "nll": 0.0, "brier": 0.0, "ece": 0.0, "mce": 0.0, "bins": []}
    n = len(pairs)
    nll = binary_nll((p for p, _ in pairs), (y for _, y in pairs))
    brier = sum((p - y) ** 2 for p, y in pairs) / n
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(bins)]
    for p, y in pairs:
        index = min(bins - 1, int(max(0.0, min(1.0, p)) * bins))
        buckets[index].append((p, y))
    result_bins = []
    ece = 0.0
    mce = 0.0
    for index, bucket in enumerate(buckets):
        if bucket:
            confidence = sum(p for p, _ in bucket) / len(bucket)
            accuracy = sum(y for _, y in bucket) / len(bucket)
            gap = abs(confidence - accuracy)
            ece += len(bucket) / n * gap
            mce = max(mce, gap)
        else:
            confidence = accuracy = gap = 0.0
        result_bins.append({
            "bin": index,
            "lower": index / bins,
            "upper": (index + 1) / bins,
            "count": len(bucket),
            "mean_confidence": confidence,
            "accuracy": accuracy,
            "gap": gap,
        })
    return {"n": n, "nll": nll, "brier": brier, "ece": ece, "mce": mce, "bins": result_bins}


def fit_group_temperatures(rows: list[dict], group_key: str, fallback: dict,
                           min_positive: int, min_negative: int) -> dict:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(str(row.get(group_key, "unknown")), []).append(row)
    fitted = {}
    for group, group_rows in sorted(groups.items()):
        positives = sum(int(row["correct"]) for row in group_rows)
        negatives = len(group_rows) - positives
        if positives < min_positive or negatives < min_negative:
            fitted[group] = {
                **fallback,
                "status": "global_fallback_insufficient_support",
                "n": len(group_rows),
                "n_positive": positives,
                "n_negative": negatives,
            }
        else:
            fitted[group] = fit_temperature(
                [row["raw_confidence"] for row in group_rows],
                [row["correct"] for row in group_rows],
            )
    return fitted
