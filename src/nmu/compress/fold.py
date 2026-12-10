"""Model folding (Wang et al., ICLR 2025), registered as ``fold`` (spec Section 9.4, M1).

Per producer convolution and root channel ``i`` (convolution plus BatchNorm):
weights ``W_i``, running mean ``mu_i``, std ``sigma_i = sqrt(var_i + eps)``, scale
``gamma_i`` and shift ``beta_i``. Normalised weights ``w~_i = W_i / sigma_i`` and
normalised mean ``m~_i = (mu_i - c_i) / sigma_i`` (``c_i`` is the convolution bias,
0 in Ultralytics). The BatchNorm input is ``z_i = w~_i x - m~_i``.

1. Features, one row per root channel (Fold-AR feature set, Wang et al. Sec. 3.1):
   for every producer ``w~_i`` (flattened) and ``gamma_i``, then for every consumer
   the outgoing weights of the channel (all copies, for SPPF and concats).
2. Clusters: ``KMeans(k, n_init=10, random_state=seed)``, or a group-size design
   (``designs``). The kept channel of a cluster is its lowest root index.
3. Merged producer, per cluster ``c``: the means ``w~_c``, ``m~_c``, ``gamma_c``,
   ``beta_c``. The convolution row is ``w~_c`` and the BatchNorm has running mean
   ``m~_c``, running variance ``1 - eps`` (so ``sigma = 1``), weight ``gamma_c`` and
   bias ``beta_c``. Consumers sum the members' outgoing weights (factor 1).
4. ``repair="ar"`` (approximate REPAIR, Wang et al. Sec. 3.2, data-free): ``w~_c``
   and ``m~_c`` are multiplied by ``N_c / sqrt(N_c + (N_c^2 - N_c) E[c])``, where
   ``E[c]`` is the mean pairwise cosine similarity of the members' ``w~_i``, per
   producer. Clusters of one channel are not rewritten at all.

No function here reads data: Fold-AR is data-free.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from nmu.compress import designs
from nmu.compress.engine import MergePlan
from nmu.compress.groups import ChannelGroup

N_INIT = 10
AR_MIN_DENOM = 1.0  # N + (N^2 - N) E[c] = |sum of unit rows|^2; floor keeps the factor <= N


def _producer_stats(model: nn.Module, group: ChannelGroup, conv_name: str) -> dict:
    """Per root channel, float64: ``wt`` (n, d), ``mt``, ``gamma``, ``beta`` (n,), ``eps``."""
    conv = model.get_submodule(conv_name)
    bn_name = group.bn_of(conv_name)
    if bn_name is None:
        raise NotImplementedError(f"fold needs a BatchNorm after producer {conv_name}.")
    bn = model.get_submodule(bn_name)
    rows = [r[0] for r in group.producer_map(conv_name)]
    w = conv.weight.detach().double().cpu()[rows].flatten(1)
    if conv.bias is not None:
        c = conv.bias.detach().double().cpu()[rows]
    else:
        c = torch.zeros(len(rows), dtype=torch.float64)
    sigma = torch.sqrt(bn.running_var.detach().double().cpu()[rows] + bn.eps)
    mu = bn.running_mean.detach().double().cpu()[rows]
    return {
        "wt": (w / sigma[:, None]).numpy(),
        "mt": ((mu - c) / sigma).numpy(),
        "gamma": bn.weight.detach().double().cpu()[rows].numpy(),
        "beta": bn.bias.detach().double().cpu()[rows].numpy(),
        "eps": float(bn.eps),
        "shape": tuple(conv.weight.shape[1:]),
    }


def features(model: nn.Module, group: ChannelGroup) -> np.ndarray:
    """The Fold feature rows (n, D), float64, of a group: producers then consumers."""
    cols = []
    for name in group.conv_producers():
        st = _producer_stats(model, group, name)
        cols += [st["wt"], st["gamma"][:, None]]
    for name, imap in group.consumers:
        w = model.get_submodule(name).weight.detach().double().cpu()
        cols.append(np.stack([w[:, idx].flatten().numpy() for idx in imap]))
    return np.concatenate(cols, axis=1)


def _kmeans(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):  # same result on every run and machine
        km = KMeans(n_clusters=k, n_init=N_INIT, random_state=seed).fit(X)
    return km.labels_


def clusters(model: nn.Module, group: ChannelGroup, k: int, ctx: dict) -> list[list[int]]:
    """Clusters of root channels, each sorted, ordered by their lowest index.

    Every channel is in exactly one cluster (singletons included).
    """
    X = features(model, group)
    n = group.n
    design = ctx.get("group_design")
    seed = int(ctx.get("seed", 0))
    if design is None:
        labels = _kmeans(X, k, seed)
    elif design["type"] == "G1":
        labels = designs.balanced_kmeans(X, k, seed)
    elif design["type"] == "G2":
        g = design["g"]
        if (n - k) % (g - 1):
            raise ValueError(f"G2: k = {k} does not match groups of {g} in n = {n}.")
        labels = np.arange(n)
        for j, mem in enumerate(designs.greedy_groups(X, g, (n - k) // (g - 1))):
            labels[mem] = n + j
    else:
        raise ValueError(f"Unknown group design {design}.")
    out: dict[int, list[int]] = {}
    for i, lab in enumerate(labels):
        out.setdefault(int(lab), []).append(i)
    return sorted(out.values(), key=lambda m: m[0])


def ar_factor(wt: np.ndarray) -> float:
    """``N / sqrt(N + (N^2 - N) E)`` for the rows ``wt`` (N, d) of one cluster.

    ``E`` is the mean pairwise cosine similarity (rows of norm 0 count as 0). One row
    gives exactly 1. The denominator is ``|sum of unit rows|^2``; it is floored at
    ``AR_MIN_DENOM`` so a cluster of opposite rows cannot give an unbounded factor.
    """
    N = len(wt)
    if N < 2:
        return 1.0
    norm = np.linalg.norm(wt, axis=1)
    safe = np.where(norm > 0, norm, 1.0)
    u = wt / safe[:, None]
    u[norm == 0] = 0.0
    cos = u @ u.T
    e = (cos.sum() - np.trace(cos)) / (N * N - N)
    denom = max(N + (N * N - N) * e, AR_MIN_DENOM)
    return float(N / np.sqrt(denom))


def merged_rows(
    model: nn.Module, group: ChannelGroup, members: list[list[int]], ar: bool
) -> dict:
    """``producer_rows`` for ``MergePlan``: merged BN-folded rows of every producer."""
    rows = {}
    write = [len(m) > 1 for m in members]
    for name in group.conv_producers():
        st = _producer_stats(model, group, name)
        k = len(members)
        weight = np.zeros((k, int(np.prod(st["shape"]))))
        bias = np.zeros(k)
        bn = {"weight": np.zeros(k), "bias": np.zeros(k), "running_var": np.zeros(k)}
        for c, mem in enumerate(members):
            wt = st["wt"][mem].mean(0)
            mt = st["mt"][mem].mean()
            gamma = st["gamma"][mem].mean()
            beta = st["beta"][mem].mean()
            if ar:
                f = ar_factor(st["wt"][mem])
                wt, mt = wt * f, mt * f
            weight[c] = gamma * wt
            bias[c] = beta - gamma * mt
            bn["weight"][c], bn["bias"][c] = gamma, beta
            bn["running_var"][c] = 1.0 - st["eps"]
        # A convolution bias stays as it is in the kept row: the engine solves the
        # running mean, so the folded bias above (m~ = (mu - c) / sigma) is exact.
        rows[name] = {
            "weight": torch.from_numpy(weight).reshape(k, *st["shape"]),
            "bias": torch.from_numpy(bias),
            "bn": {key: torch.from_numpy(v) for key, v in bn.items()},
            "write": write,
        }
    return rows


def plan(model: nn.Module, group: ChannelGroup, k: int, ctx: dict) -> MergePlan:
    """The Fold plan of one group (``ctx``: ``repair``, ``seed``, ``group_design``)."""
    members = clusters(model, group, k, ctx)
    ar = ctx.get("repair") == "ar"
    return MergePlan(
        keep=[m[0] for m in members],
        members=members,
        producer_rows=merged_rows(model, group, members, ar),
        consumer_coef=[[1.0] * len(m) for m in members],
    )
