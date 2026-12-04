"""Partner map: 10 disjoint class pairs from a confusion matrix (spec Section 7.2)."""

import json

import numpy as np
import pytest

from nmu import flips

N = 20


def _known_pairs():
    """10 fixed pairs that are not the trivial (0, 1), (2, 3), ... pairing."""
    perm = np.random.default_rng(123).permutation(N)
    return sorted(tuple(sorted((int(perm[2 * k]), int(perm[2 * k + 1])))) for k in range(10))


def _noise(seed, high=5):
    return np.random.default_rng(seed).integers(0, high, size=(N, N)).astype(float)


def _check_involution(m):
    assert sorted(m) == list(range(N))
    for c in range(N):
        assert m[c] != c
        assert m[m[c]] == c
        assert 0 <= m[c] < N


def test_known_optimum():
    pairs = _known_pairs()
    c = _noise(0)
    for a, b in pairs:  # one direction only: the map must make the matrix symmetric
        c[b, a] += 1000
    m = flips.build_partner_map(c)
    got = sorted({tuple(sorted((k, v))) for k, v in m.items()})
    assert got == pairs


def test_optimum_beats_greedy():
    # Greedy would take (0, 1) with weight 10 and then be stuck with (2, 3) = 0.
    # The optimum takes (0, 2) and (1, 3), total 9 + 9 = 18.
    c = np.zeros((N, N))
    c[0, 1], c[0, 2], c[1, 3] = 10, 9, 9
    for k in range(4, N, 2):
        c[k, k + 1] = 1
    m = flips.build_partner_map(c)
    assert m[0] == 2 and m[1] == 3


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_involution(seed):
    c = np.zeros((N, N)) if seed == 0 else np.random.default_rng(seed).random((N, N)) * 50
    m = flips.build_partner_map(c)
    assert len(m) == N
    _check_involution(m)


def test_diagonal_ignored():
    c = _noise(7)
    big = c.copy()
    np.fill_diagonal(big, 1e6)  # correct detections must not change the pairs
    assert flips.build_partner_map(big) == flips.build_partner_map(c)


def test_background_dropped():
    c21 = np.random.default_rng(5).integers(0, 30, size=(N + 1, N + 1)).astype(float)
    c21[N, :] = 1e5  # huge background counts must not matter
    c21[:, N] = 1e5
    assert flips.build_partner_map(c21) == flips.build_partner_map(c21[:N, :N])


def test_deterministic():
    c = _noise(11, high=3)  # many ties
    first = flips.build_partner_map(c)
    for _ in range(10):
        assert flips.build_partner_map(c.copy()) == first


@pytest.mark.parametrize(
    "bad",
    [np.zeros((19, 19)), np.zeros((20, 21)), np.zeros((N, N, 1)), -np.ones((N, N)),
     np.full((N, N), np.nan)],
)  # fmt: skip
def test_bad_matrix_is_error(bad):
    with pytest.raises(ValueError):
        flips.build_partner_map(bad)


def test_write_and_load(tmp_path):
    c = _noise(3, high=40)
    path = flips.write_partner_map(c, "T-yolov8n-clean_s0-e100", tmp_path)
    assert path == tmp_path / "partner_map.json"
    m = flips.load_partner_map(path)
    assert m == flips.build_partner_map(c)
    data = json.loads(path.read_text())
    assert data["source_run"] == "T-yolov8n-clean_s0-e100"
    assert len(data["pairs"]) == 10
    assert sorted(x for p in data["pairs"] for x in p) == list(range(N))
    assert data["map"] == {str(k): v for k, v in m.items()}
    assert data["confusion_csv"] == "partner_confusion.csv"  # outside the repo: next to the JSON
    rows = (tmp_path / "partner_confusion.csv").read_text().splitlines()
    assert len(rows) == N + 1
    counts = np.array([r.split(",")[1:] for r in rows[1:]], dtype=float)
    np.testing.assert_array_equal(counts, c)
    first = path.read_bytes(), (tmp_path / "partner_confusion.csv").read_bytes()
    flips.write_partner_map(c, "T-yolov8n-clean_s0-e100", tmp_path)
    assert (path.read_bytes(), (tmp_path / "partner_confusion.csv").read_bytes()) == first


def test_write_rejects_fractional_counts(tmp_path):
    with pytest.raises(ValueError, match="whole"):
        flips.write_partner_map(_noise(1) + 0.5, "x", tmp_path)


def test_load_rejects_bad_map(tmp_path):
    good = flips.write_partner_map(_noise(2, high=9), "x", tmp_path)
    data = json.loads(good.read_text())
    data["map"]["0"], data["map"]["1"] = 0, 0  # fixed point, not a swap
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        flips.load_partner_map(bad)


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_partner_map"):
        flips.load_partner_map(tmp_path / "partner_map.json")
