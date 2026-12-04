"""Synthetic split lists and labels for fast tests, and a fixed partner map."""

import numpy as np

from nmu import flips

PM = {c: c ^ 1 for c in range(20)}  # pairs (0, 1), (2, 3), ..., (18, 19)


def _synthetic_source(n_train=10_000, n_val=600, n_test=300, empty=0.03, seed=2026):
    """Random labels with realistic IDs. About 3% of images have no box."""
    rng = np.random.default_rng(seed)
    ids = [f"voc07_{i:06d}" for i in range(n_train // 2)]
    ids += [f"voc12_2008_{i:06d}" for i in range(n_train - n_train // 2)]
    val = [f"voc12_2011_{i:06d}" for i in range(n_val)]
    test = [f"voc07_{i:06d}" for i in range(n_train, n_train + n_test)]
    labels = {}
    for image_id in ids + val:
        n = 0 if rng.random() < empty else int(rng.integers(1, 7))
        arr = np.zeros((n, 5), np.float32)
        arr[:, 0] = rng.integers(0, 20, n)
        arr[:, 1:] = rng.random((n, 4), dtype=np.float32)
        labels[image_id] = arr
    return flips.Source(train=tuple(sorted(ids)), val=tuple(sorted(val)), test=tuple(test),
                        labels=labels)  # fmt: skip


SYNTH = _synthetic_source()
