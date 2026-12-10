"""M06a Task 1: split-free conversion and coupled channel groups."""

from __future__ import annotations

import pytest
import torch

from compress_helpers import MODELS, coco_model, max_diff, outputs
from nmu.compress.convert import to_split_free
from nmu.compress.groups import build_groups, protected_layers
from nmu.compress.modules import C2fSplit


@pytest.fixture(scope="module", params=MODELS)
def pair(request):
    model = coco_model(request.param)
    return request.param, model, to_split_free(model)


def test_conversion_exact(pair):
    _, model, conv = pair
    assert not any(type(m).__name__ in ("C2f", "C3k2") for m in conv.modules())
    assert sum(isinstance(m, C2fSplit) for m in conv.modules()) >= 8
    assert any(type(m).__name__ in ("C2f", "C3k2") for m in model.modules())  # not in place
    a, b = model.double(), conv.double()  # float64: rounding noise far below the bound
    try:
        torch.manual_seed(0)
        for _ in range(2):
            x = torch.randn(1, 3, 640, 640, dtype=torch.float64)
            assert max_diff(outputs(a, x), outputs(b, x)) < 1e-5
    finally:
        model.float(), conv.float()


@pytest.fixture(scope="module", params=MODELS)
def grouped(request):
    conv = to_split_free(coco_model(request.param))
    return request.param, conv, build_groups(conv)


def test_groups_build(grouped):
    _, model, groups = grouped
    assert len(groups) > 40
    protected = {id(m) for m in protected_layers(model)}
    for g in groups:
        assert g.n > 0
        assert len(g.consumers) >= 1
        assert g.region in ("backbone", "neck", "head")
        for pname, kind, imap in g.producers:
            assert id(model.get_submodule(pname)) not in protected, pname
            assert len(imap) == g.n
        for cname, imap in g.consumers:
            assert len(imap) == g.n
    stem = model.model[0].conv
    assert all(id(stem) != id(model.get_submodule(p)) for g in groups for p, _, _ in g.producers)
    assert [g.gid for g in groups] == list(range(len(groups)))


def test_group_kinds_present(grouped):
    name, _, groups = grouped
    kinds = set().union(*(g.kinds for g in groups))
    assert {"concat", "residual", "sppf", "head"} <= kinds
    sppf = [g for g in groups if "sppf" in g.kinds]
    assert len(sppf) == 1
    assert any(len(imap[0]) == 4 for _, imap in sppf[0].consumers)
    if name == "yolo11n":
        assert "depthwise" in kinds
        assert any("depthwise" in g.kinds and g.region == "head" for g in groups)
        assert any("depthwise" in g.kinds and g.region == "neck" for g in groups)
