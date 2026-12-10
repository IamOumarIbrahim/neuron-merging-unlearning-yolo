"""Group-size designs for ``fold`` (spec Section 13).

``group_design`` is ``None`` (the default: k-means with ``k = keep_count(n, p)``) or
a dict ``{"type": "G1" | "G2", "g": g}``:

* **G1** (cliff curve): every channel is merged into clusters of about ``g``
  channels. ``k = max(8, ceil(n / g))`` clusters, each with ``q = floor(n / k)`` or
  ``q + 1`` members (balanced k-means). ``p`` is ignored.
* **G2** (fixed budget): ``m = floor(p n / (g - 1))`` groups of exactly ``g``
  channels, all other channels untouched (greedy nearest neighbours). ``m`` is also
  capped so that the groups fit (``m g <= n``) and at least 8 channels remain. A
  group with ``m = 0`` is skipped as infeasible.
"""

from __future__ import annotations

import math

import numpy as np

MIN_KEEP = 8
ROUNDS = 20  # balanced k-means: assignment and update rounds


def parse(text: str) -> dict:
    """``"G1:5"`` -> ``{"type": "G1", "g": 5}``."""
    kind, _, g = text.partition(":")
    design = {"type": kind.strip().upper(), "g": int(g)} if g else {"type": kind.strip().upper()}
    check(design)
    return design


def check(design: dict) -> None:
    if not isinstance(design, dict) or design.get("type") not in ("G1", "G2"):
        raise ValueError(f'group_design must be {{"type": "G1" or "G2", "g": g}}, got {design}.')
    g = design.get("g")
    if not isinstance(g, int) or isinstance(g, bool) or g < 2:
        raise ValueError(f"group_design g must be an integer >= 2, got {g}.")


def g2_count(n: int, p: float, g: int) -> int:
    """Number of G2 groups of exactly ``g`` channels in a group of ``n`` channels."""
    m = math.floor(round(p * n / (g - 1), 9))
    return max(0, min(m, n // g, (n - MIN_KEEP) // (g - 1)))


def keep_for(design: dict, n: int, p: float) -> tuple[int, str | None]:
    """``(k, reason)``: channels kept under ``design``; ``reason`` is set when skipped."""
    check(design)
    g = design["g"]
    if design["type"] == "G1":
        k = max(MIN_KEEP, math.ceil(n / g))
        return (n, "k>=n") if k >= n else (k, None)
    m = g2_count(n, p, g)
    if m == 0:
        return n, "infeasible"
    return n - m * (g - 1), None


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


def _sq_dist(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances, rows of ``x`` to rows of ``c`` (never negative)."""
    d = (x * x).sum(1)[:, None] + (c * c).sum(1)[None, :] - 2.0 * (x @ c.T)
    return np.maximum(d, 0.0)


def balanced_kmeans(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Labels ``0 .. k-1`` of a k-means clustering with sizes ``floor(n/k)`` or one more.

    k-means++ start (``seed``), then ``ROUNDS`` rounds of (a) an optimal assignment
    of channels to slots (``scipy.optimize.linear_sum_assignment``) and (b) a
    centroid update. Each cluster has ``q = floor(n / k)`` normal slots and one extra
    slot whose cost carries a penalty above any distance, so exactly ``n - k q``
    clusters get ``q + 1`` members.
    """
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import kmeans_plusplus
    from threadpoolctl import threadpool_limits

    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if not 1 <= k <= n:
        raise ValueError(f"k must be in [1, n = {n}], got {k}.")
    q = n // k
    slot_cluster = np.concatenate([np.repeat(np.arange(k), q), np.arange(k)])
    extra = np.concatenate([np.zeros(k * q, dtype=bool), np.ones(k, dtype=bool)])
    with threadpool_limits(limits=1):
        centers, _ = kmeans_plusplus(X, n_clusters=k, random_state=seed)
        labels = None
        for _ in range(ROUNDS):
            d = _sq_dist(X, centers)
            cost = d[:, slot_cluster]
            cost[:, extra] += d.max() * 2.0 + 1.0  # above any distance
            rows, cols = linear_sum_assignment(cost)
            new = np.empty(n, dtype=np.int64)
            new[rows] = slot_cluster[cols]
            if labels is not None and np.array_equal(new, labels):
                break  # a fixed point: later rounds give the same result
            labels = new
            centers = np.stack([X[labels == c].mean(0) for c in range(k)])
    return labels


def greedy_groups(X: np.ndarray, g: int, m: int) -> list[list[int]]:
    """``m`` disjoint groups of exactly ``g`` channels, each sorted, in the order formed.

    While fewer than ``m`` groups exist: the unassigned channel whose ``g - 1``
    nearest unassigned neighbours have the smallest summed squared distance forms a
    group with them (ties: lower index).
    """
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if m * g > n:
        raise ValueError(f"{m} groups of {g} do not fit in {n} channels.")
    d = _sq_dist(X, X)
    free = np.ones(n, dtype=bool)
    groups: list[list[int]] = []
    for _ in range(m):
        idx = np.flatnonzero(free)
        sub = d[np.ix_(idx, idx)]
        np.fill_diagonal(sub, np.inf)
        # g - 1 nearest neighbours of every free channel (stable: ties by index)
        order = np.argsort(sub, axis=1, kind="stable")[:, : g - 1]
        cost = np.take_along_axis(sub, order, axis=1).sum(1)
        best = int(np.argmin(cost))  # first minimum: lowest channel index
        members = sorted([int(idx[best]), *(int(idx[j]) for j in order[best])])
        groups.append(members)
        free[members] = False
    return groups
