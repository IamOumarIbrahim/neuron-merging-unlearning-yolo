import importlib

import pytest


def test_nmu_imports():
    import nmu

    assert nmu.__version__ == "0.1.0"


def test_ultralytics_pinned():
    import ultralytics

    import nmu

    assert ultralytics.__version__ == nmu.ULTRALYTICS_VERSION


@pytest.mark.parametrize(
    "module",
    [
        "torch",
        "torchvision",
        "ultralytics",
        "torch_pruning",
        "onnx",
        "onnxruntime",
        "sklearn",
        "scipy",
        "numpy",
        "pandas",
        "yaml",
        "networkx",
        "pynvml",
    ],
)
def test_dependencies_import(module):
    importlib.import_module(module)


@pytest.mark.gpu
def test_cuda_available():
    import torch

    assert torch.cuda.is_available()
    assert "4060" in torch.cuda.get_device_name(0)
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.half)
    b = torch.randn(1024, 1024, device="cuda", dtype=torch.half)
    c = a @ b
    torch.cuda.synchronize()
    assert torch.isfinite(c).all().item()
