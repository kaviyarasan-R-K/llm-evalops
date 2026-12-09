import math
from collections import Counter

import numpy as np


def psi(reference, current, bins: int = 10, eps: float = 1e-4):
    ref = np.asarray([x for x in reference if x is not None], dtype=float)
    cur = np.asarray([x for x in current if x is not None], dtype=float)
    if len(ref) < 2 or len(cur) < 1:
        return None
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                                   # reference is (almost) constant
        return 0.0 if (len(set(np.round(cur, 9))) == 1 and abs(cur[0] - ref[0]) < 1e-9) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, bins=edges)[0] / len(ref)
    c = np.histogram(cur, bins=edges)[0] / len(cur)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def total_variation(reference_labels, current_labels):
    ref, cur = Counter(reference_labels), Counter(current_labels)
    if not ref or not cur:
        return None
    nr, nc = sum(ref.values()), sum(cur.values())
    return 0.5 * sum(abs(ref[k] / nr - cur[k] / nc) for k in set(ref) | set(cur))


def describe_psi(value) -> str:
    if value is None:
        return "not enough data"
    if math.isinf(value):
        return "large shift"
    return "stable" if value < 0.1 else ("moderate shift" if value < 0.25 else "large shift")
