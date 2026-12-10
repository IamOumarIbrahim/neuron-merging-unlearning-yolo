"""Split-free blocks that replace Ultralytics C2f and C3k2.

They live here, in an importable package, so a saved compressed model unpickles
with ``YOLO(path)`` and ``torch.load``.
"""

from __future__ import annotations

import torch
from torch import nn


class C2fSplit(nn.Module):
    """C2f (and C3k2) without ``chunk`` or ``split``.

    The original first 1x1 convolution ``cv1`` makes ``2c`` channels and its output is
    cut in two halves. Here ``cv0`` makes the first half and ``cv1`` the second half,
    so each half is its own layer with its own coupled channel group. ``m`` (the
    bottlenecks) and ``cv2`` are the original modules.
    """

    def __init__(self, cv0: nn.Module, cv1: nn.Module, cv2: nn.Module, m: nn.ModuleList):
        super().__init__()
        self.cv0 = cv0
        self.cv1 = cv1
        self.cv2 = cv2
        self.m = m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self.cv0(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
