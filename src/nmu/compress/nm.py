"""Neuron Merging (Kim et al., NeurIPS 2020) adapted to SiLU, registered as ``nm_silu``,
``nm_silu_noshift`` and ``nm_vanilla`` (spec Section 9.4, M3).

In BN-folded form a producer channel is ``y_i = a_i x + b_i`` (pre-activation, after
BatchNorm). If a removed channel ``r`` points the same way as a kept channel ``q``
(``a_r = S a_q``), then ``y_r = S y_q + B`` with ``S = |a_r| / |a_q|`` and
``B = b_r - S b_q``: Eq. 8 of Kim et al. written with folded weights.

1. Kept channels: the ``k`` largest L2 norms of the folded weights, concatenated
   over every producer of the group (ties: lower index kept).
2. Partner of a removed channel (Algorithm 3): distance
   ``lam (1 - cos) + (1 - lam) |B| / S`` (bias distance divided by its maximum over
   the kept channels, ``|B|`` is the mean over producers), ``lam = 0.8``.
3. If ``cos >= t`` the removed channel's outgoing weights, times ``alpha``, are
   added to the partner's. Otherwise the channel is dropped. Producers do not change.
   With ``f = SiLU(S z + B)``, ``g = SiLU(z)``, ``z ~ N(beta_q, gamma_q^2)`` (64-node
   Gauss-Hermite quadrature, coefficients averaged over producers):

   * ``nm_silu``: the least-squares fit with an intercept, ``f ~ alpha g + delta``,
     ``alpha = Cov(f, g) / Var(g)``, ``delta = E[f] - alpha E[g]`` (``silu_affine``).
     The engine moves ``delta`` into every consumer (``MergePlan.consumer_shift``).
     If the group feeds an SPPF block, a channel with ``alpha < 0`` is dropped: max
     pooling keeps ``alpha g + delta`` exact only for ``alpha >= 0``.
   * ``nm_silu_noshift`` (ablation, the M06b version): ``alpha = E[f g] / E[g^2]``
     (``silu_alpha``), no intercept.
   * ``nm_vanilla``: ``alpha = S`` (exact for ReLU), no intercept.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from torch import nn

from nmu.compress.engine import MergePlan, folded_affine
from nmu.compress.groups import ChannelGroup

LAMBDA = 0.8
T_DEFAULT = 0.1
GH_NODES = 64
METHODS = ("nm_silu", "nm_silu_noshift", "nm_vanilla")


@lru_cache(maxsize=1)
def _hermgauss() -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.hermite.hermgauss(GH_NODES)
    return x, w / np.sqrt(np.pi)


def _silu(z: np.ndarray) -> np.ndarray:
    from scipy.special import expit

    return z * expit(z)


def silu_alpha(S: float, B: float, mu: float, sigma: float) -> float:
    """``E[SiLU(S z + B) SiLU(z)] / E[SiLU(z)^2]`` for ``z ~ N(mu, sigma^2)``.

    ``sigma`` is a BatchNorm scale and may be negative: ``|sigma|`` is used. If
    ``E[SiLU(z)^2]`` is 0 (the kept channel is always 0) the ReLU rule ``S`` is returned.
    """
    x, w = _hermgauss()
    z = float(mu) + np.sqrt(2.0) * abs(float(sigma)) * x
    base = _silu(z)
    den = float(np.sum(w * base * base))
    if not den > 1e-300:
        return float(S)
    num = float(np.sum(w * _silu(float(S) * z + float(B)) * base))
    return num / den


def silu_affine(S: float, B: float, mu: float, sigma: float) -> tuple[float, float]:
    """``(alpha, delta)`` of the least-squares fit ``SiLU(S z + B) ~ alpha SiLU(z) + delta``.

    ``z ~ N(mu, sigma^2)``, ``alpha = Cov(f, g) / Var(g)``, ``delta = E[f] - alpha E[g]``.
    ``|sigma|`` is used. If ``Var(g)`` is 0 (numerically: below ``1e-20 E[g^2]``) the
    ReLU rule ``(S, 0)`` is returned.
    """
    x, w = _hermgauss()
    z = float(mu) + np.sqrt(2.0) * abs(float(sigma)) * x
    g = _silu(z)
    f = _silu(float(S) * z + float(B))
    eg, ef = float(np.sum(w * g)), float(np.sum(w * f))
    gc = g - eg
    var = float(np.sum(w * gc * gc))
    if not var > 1e-20 * float(np.sum(w * g * g)) or not var > 0.0:
        return float(S), 0.0
    alpha = float(np.sum(w * (f - ef) * gc)) / var
    return alpha, ef - alpha * eg


def _producer_data(model: nn.Module, group: ChannelGroup) -> list[dict]:
    """Per producer convolution, float64 numpy, rows in root order: a, b, gamma, beta."""
    out = []
    for name in group.conv_producers():
        conv = model.get_submodule(name)
        bn_name = group.bn_of(name)
        if bn_name is None:
            raise NotImplementedError(f"NM needs a BatchNorm after producer {name}.")
        bn = model.get_submodule(bn_name)
        rows = [r[0] for r in group.producer_map(name)]
        a, b = folded_affine(conv, bn)
        out.append({
            "a": a.double().cpu()[rows].flatten(1).numpy(),
            "b": b.double().cpu()[rows].numpy(),
            "gamma": bn.weight.detach().double().cpu()[rows].numpy(),
            "beta": bn.bias.detach().double().cpu()[rows].numpy(),
        })  # fmt: skip
    return out


def keep_by_norm(model: nn.Module, group: ChannelGroup, k: int) -> list[int]:
    """The ``k`` root channels with the largest folded-weight norm, sorted."""
    A = np.concatenate([d["a"] for d in _producer_data(model, group)], axis=1)
    norm = np.linalg.norm(A, axis=1)
    order = sorted(range(group.n), key=lambda i: (-float(norm[i]), i))
    return sorted(order[:k])


def partners(
    data: list[dict], keep: list[int], removed: list[int], lam: float = LAMBDA
) -> list[tuple[int, int, float, float, list[float]]]:
    """For each removed channel: ``(r, partner q, cos, S, [B per producer])``."""
    A = np.concatenate([d["a"] for d in data], axis=1)
    norm = np.linalg.norm(A, axis=1)
    keep_a = np.asarray(keep)
    out = []
    for r in removed:
        nq = norm[keep_a]
        nr = norm[r]
        with np.errstate(divide="ignore", invalid="ignore"):
            cos = np.where((nq > 0) & (nr > 0), A[keep_a] @ A[r] / (nq * nr), 0.0)
            S = np.where(nq > 0, nr / nq, 0.0)
            Bs = np.stack([d["b"][r] - S * d["b"][keep_a] for d in data])  # (P, kq)
            bias = np.abs(Bs).mean(0) / S
        bias = np.where(np.isfinite(bias), bias, np.inf)
        finite = bias[np.isfinite(bias)]
        top = finite.max() if finite.size else 0.0
        if top > 0:
            bias_dist = np.where(np.isfinite(bias), bias / top, 1.0)
        else:
            bias_dist = np.where(np.isfinite(bias), 0.0, 1.0)
        dist = lam * (1.0 - cos) + (1.0 - lam) * bias_dist
        j = int(np.argmin(dist))  # first minimum: lowest kept index
        out.append((int(r), int(keep_a[j]), float(cos[j]), float(S[j]), [float(v) for v in Bs[:, j]]))
    return out


def plan(model: nn.Module, group: ChannelGroup, k: int, ctx: dict) -> MergePlan:
    """The NM plan of one group.

    ``ctx["t"]``: cosine threshold (default 0.1). ``ctx["method"]``: ``nm_silu``
    (default), ``nm_silu_noshift`` or ``nm_vanilla`` (see the module docstring).
    """
    method = ctx.get("method", "nm_silu")
    if method not in METHODS:
        raise ValueError(f"Unknown NM method {method}, expected one of {METHODS}.")
    t = ctx.get("t")
    t = T_DEFAULT if t is None else float(t)
    data = _producer_data(model, group)
    keep = keep_by_norm(model, group, k)
    kept = set(keep)
    removed = [i for i in range(group.n) if i not in kept]
    sppf = method == "nm_silu" and "sppf" in group.kinds
    extra: dict[int, list[tuple[int, float, float]]] = {q: [] for q in keep}
    for r, q, cos, S, Bs in partners(data, keep, removed):
        if not cos >= t:
            continue  # dropped: plain pruning of r
        delta = 0.0
        if method == "nm_silu":
            fits = [silu_affine(S, B, d["beta"][q], d["gamma"][q])
                    for d, B in zip(data, Bs, strict=True)]  # fmt: skip
            alpha = float(np.mean([a for a, _ in fits]))
            delta = float(np.mean([dl for _, dl in fits]))
            if sppf and alpha < 0:
                continue  # max pooling breaks alpha g + delta: drop r
        elif method == "nm_silu_noshift":
            alpha = float(np.mean([
                silu_alpha(S, B, d["beta"][q], d["gamma"][q]) for d, B in zip(data, Bs, strict=True)
            ]))  # fmt: skip
        else:
            alpha = S
        extra[q].append((r, alpha, delta))
    members, coefs, shifts = [], [], []
    for q in keep:
        trip = sorted(extra[q])
        members.append([q, *(r for r, _, _ in trip)])
        coefs.append([1.0, *(a for _, a, _ in trip)])
        shifts.append([0.0, *(d for _, _, d in trip)])
    return MergePlan(keep=keep, members=members, producer_rows=None, consumer_coef=coefs,
                     consumer_shift=shifts if method == "nm_silu" else None)  # fmt: skip
