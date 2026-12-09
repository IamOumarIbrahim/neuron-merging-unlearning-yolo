"""The four unlearning methods on the small case (``tests/unlearn_case.py``).

Every method runs once per test session (module fixture) with grid setting c0, at
320 px and batch 16, and with 1 epoch where epochs apply, except SCRUB. SCRUB runs
c0 as it is (m = 1, 3 epochs, about 5 s): with 1 epoch the small case gives it only
2 max steps against 14 min steps (4 of the 16 are skipped by the AMP gradient
scaler, as in Ultralytics), and its bad score moved by noise only (0.215 to 0.230,
and 0.214 with no max step at all). With c0 it falls to about 0.17.
"""

import math
from copy import deepcopy

import pytest
import torch

import unlearn_case as case
from nmu.eval import run
from nmu.unlearn import GRIDS, bad_score_mean, ssd, unlearn

pytestmark = [pytest.mark.slow, pytest.mark.gpu]


def c0_one_epoch(method: str) -> dict:
    hp = dict(GRIDS[method][0])
    if "epochs" in hp and method != "scrub":
        hp["epochs"] = 1
    return hp


@pytest.fixture(scope="module")
def data():
    return case.build_views()


@pytest.fixture(scope="module")
def original(data):
    return run.as_module(case.original_model())


@pytest.fixture(scope="module")
def before(original):
    return bad_score_mean(original, view=case.FORGET, imgsz=case.IMGSZ)


@pytest.fixture(scope="module")
def results(original, data):
    """{method: (module, info)} for c0 with 1 epoch, plus the input state to check it is kept."""
    state = {k: v.clone() for k, v in original.state_dict().items()}
    out = {}
    for method in ("ft", "neggrad_plus", "scrub", "ssd"):
        out[method] = unlearn(original, method, None, c0_one_epoch(method), 0, data=data, **case.KW)
    return out, state


def conv_weight_names(model) -> set[str]:
    return {f"{n}.weight" for n, m in model.named_modules() if isinstance(m, torch.nn.Conv2d)}


def test_input_model_unchanged(original, results):
    _, state = results
    now = original.state_dict()
    assert all(torch.equal(now[k], v) for k, v in state.items())


@pytest.mark.parametrize("method", ["neggrad_plus", "scrub", "ssd"])
def test_each_method_lowers_bad_score(method, results, before):
    out, _ = results
    model, info = out[method]
    after = bad_score_mean(model, view=case.FORGET, imgsz=case.IMGSZ)
    print(f"{method}: bad score {before:.4f} -> {after:.4f} ({info['wall_s']:.1f} s)")
    assert after < before


def test_ft_runs(original, results):
    out, _ = results
    model, info = out["ft"]
    assert info["method"] == "ft" and info["hparams"]["epochs"] == 1
    assert info["steps"] == math.ceil(case.N_RETAIN / 16)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    changed = [k for k, v in model.state_dict().items()
               if v.is_floating_point() and not torch.equal(v, original.state_dict()[k].to(v.device))]  # fmt: skip
    assert len(changed) > 100


def test_fp32_and_timing(results):
    out, _ = results
    for method, (model, info) in out.items():
        assert {"method", "hparams", "wall_s", "energy_kwh", "steps"} <= info.keys(), method
        assert info["method"] == method
        assert info["wall_s"] > 0, method
        assert info["energy_kwh"] is not None and info["energy_kwh"] >= 0, method
        assert info["steps"] > 0, method
        assert all(t.dtype == torch.float32 for t in model.state_dict().values()
                   if t.is_floating_point()), method  # fmt: skip
        assert not model.training, method
        assert next(model.parameters()).device.type == "cpu", method
    assert out["ssd"][1]["n_dampened"] >= 0


def test_losses_finite(original, data):
    """SCRUB's max steps (2 max epochs of 2) must not drive the loss to minus infinity."""
    hp = {"m": 2, "epochs": 2}
    _, info = unlearn(original, "scrub", None, hp, 0, data=data, **case.KW)
    log = info["loss_log"]
    phases = [row["phase"] for row in log]
    assert phases.count("max") == 2 * math.ceil(case.N_FORGET / 16)
    assert phases.count("min") == 2 * math.ceil(case.N_RETAIN / 16)
    for row in log:
        assert all(math.isfinite(v) for k, v in row.items() if isinstance(v, float)), row
    assert all(row["loss"] <= 0 for row in log if row["phase"] == "max")


def test_ssd_only_conv_weights(original, data):
    """SSD changes exactly the convolution-weight elements with I_forget > alpha * I_all."""
    alpha, lam = GRIDS["ssd"][0]["alpha"], GRIDS["ssd"][0]["lam"]
    imp_all, imp_forget = ssd.importances(original, data, seed=0, batch=16)
    model, info = unlearn(original, "ssd", None, {"alpha": alpha, "lam": lam}, 0, data=data,
                          **case.KW)  # fmt: skip
    before, after = original.state_dict(), model.state_dict()
    convs = conv_weight_names(original)
    assert set(imp_all) == set(imp_forget) and set(imp_all) <= convs
    n_mask = 0
    for key, old in before.items():
        new = after[key].to(old.device)
        if key not in imp_all:
            assert torch.equal(new, old), key  # BatchNorm statistics, biases, DFL: unchanged
            continue
        mask = (imp_forget[key] > alpha * imp_all[key]).to(old.device)
        n_mask += int(mask.sum())
        changed = new != old
        assert not (changed & ~mask).any(), key
        assert torch.equal(changed, mask & (old != 0)), key
        factor = torch.clamp(lam * imp_all[key] / imp_forget[key], max=1).to(old.device)
        assert torch.allclose(new[mask], old[mask] * factor[mask], rtol=1e-6, atol=0)
    assert info["n_dampened"] == n_mask > 0
    for name in ("running_mean", "running_var", "num_batches_tracked"):
        keys = [k for k in before if k.endswith(name)]
        assert keys and all(torch.equal(after[k], before[k]) for k in keys)


def test_ssd_deterministic(original, data):
    hp = dict(GRIDS["ssd"][0])
    a, info_a = unlearn(original, "ssd", None, hp, 0, data=data, **case.KW)
    b, info_b = unlearn(deepcopy(original), "ssd", None, hp, 0, data=data, **case.KW)
    sa, sb = a.state_dict(), b.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert info_a["n_dampened"] == info_b["n_dampened"]


def test_half_input_gives_fp32(data):
    """The study's original models are saved in FP16. They are edited and returned in FP32."""
    half = run.as_module(case.original_model()).half()
    model, _ = unlearn(half, "ssd", None, dict(GRIDS["ssd"][0]), 0, data=data, **case.KW)
    assert all(t.dtype == torch.float32 for t in model.state_dict().values() if t.is_floating_point())
    assert next(half.parameters()).dtype == torch.float16  # the input is not changed
