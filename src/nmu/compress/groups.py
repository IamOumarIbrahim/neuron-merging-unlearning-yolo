"""Coupled channel groups of a split-free YOLOv8 or YOLO11 model (Torch-Pruning DepGraph).

A *group* is a set of channels that must be merged or removed together: the output
channels of one or more producer layers (convolutions, depthwise convolutions and
their BatchNorms) and the matching input channels of every consumer layer. Channels
are counted in the group's *root* index space ``0 .. n-1``. Each producer and
consumer has an *index map*: for root channel ``r``, ``index_map[r]`` is the list of
that layer's channel indices that carry ``r``. A producer has exactly one index per
root channel. A consumer that reads a concat has one index per copy (SPPF: four).

Protected layers (spec Section 9.6) are never producers of a returned group: the
stem convolution, the final 1x1 convolution of every box and class branch of the
detection head, the DFL layer and the whole C2PSA block (YOLO11). Their input side is
still adjusted as a consumer.

Torch-Pruning cannot trace through C2PSA attention. During tracing each C2PSA is run
as one opaque autograd node, and a custom pruner prunes only the input channels of
its first convolution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch_pruning as tp
from torch import nn

KINDS = ("plain", "concat", "residual", "sppf", "head", "depthwise")


# ---------------------------------------------------------------------------
# C2PSA as one opaque layer
# ---------------------------------------------------------------------------


class _Opaque(torch.autograd.Function):
    """Runs ``fn(x)`` without recording its inside: one autograd node from x to y."""

    @staticmethod
    def forward(ctx, x, fn):
        with torch.no_grad():
            return fn(x)

    @staticmethod
    def backward(ctx, grad):
        return None, None


def _opaque_forward(fn):
    def forward(x):
        return _Opaque.apply(x, fn)

    return forward


class C2PSAPruner(tp.pruner.BasePruningFunc):
    """C2PSA is protected: only its input channels (``cv1``'s input) may be removed."""

    def prune_out_channels(self, layer: nn.Module, idxs):
        raise RuntimeError("C2PSA output channels are protected.")

    def prune_in_channels(self, layer: nn.Module, idxs):
        tp.prune_conv_in_channels(layer.cv1.conv, idxs)
        return layer

    def get_out_channels(self, layer: nn.Module) -> int:
        return layer.cv2.conv.out_channels

    def get_in_channels(self, layer: nn.Module) -> int:
        return layer.cv1.conv.in_channels


def _c2psa_type():
    from ultralytics.nn.modules.block import C2PSA

    return C2PSA


# ---------------------------------------------------------------------------
# Model structure
# ---------------------------------------------------------------------------


def layers(model: nn.Module) -> nn.ModuleList:
    """The top-level layer list (``model.model``) of an Ultralytics detection model."""
    seq = getattr(model, "model", None)
    if not isinstance(seq, nn.Sequential | nn.ModuleList):
        raise TypeError("Expected an Ultralytics DetectionModel (with a .model layer list).")
    return seq


def region_bounds(model: nn.Module) -> tuple[int, int]:
    """(last backbone layer index, head layer index).

    YOLOv8: backbone 0-9, neck 10-21, head 22. YOLO11: backbone 0-10, neck 11-22,
    head 23. The backbone length comes from the model YAML.
    """
    seq = layers(model)
    yaml = getattr(model, "yaml", None) or {}
    n_backbone = len(yaml.get("backbone", [])) or None
    if n_backbone is None:
        from ultralytics.nn.modules.block import C2PSA, SPPF

        idx = [i for i, m in enumerate(seq) if isinstance(m, SPPF | C2PSA)]
        if not idx:
            raise ValueError("Cannot find the end of the backbone.")
        n_backbone = max(idx) + 1
    return n_backbone - 1, len(seq) - 1


def layer_index(name: str) -> int:
    """``model.12.cv1.conv`` -> 12."""
    parts = name.split(".")
    if len(parts) < 2 or parts[0] != "model" or not parts[1].isdigit():
        raise ValueError(f"Not a layer of model.model: {name}")
    return int(parts[1])


def region_of(model: nn.Module, name: str) -> str:
    last_backbone, head = region_bounds(model)
    i = layer_index(name)
    if i <= last_backbone:
        return "backbone"
    if i >= head:
        return "head"
    return "neck"


def protected_layers(model: nn.Module) -> list[nn.Module]:
    """Layers whose output channels are never merged or pruned (spec Section 9.6)."""
    seq = layers(model)
    out: list[nn.Module] = []
    stem = seq[0]
    out.append(stem.conv if hasattr(stem, "conv") else stem)
    det = seq[-1]
    for attr in ("cv2", "cv3", "one2one_cv2", "one2one_cv3"):
        branches = getattr(det, attr, None)
        if branches is None:
            continue
        for branch in branches:
            out.append(branch[-1])
    dfl = getattr(det, "dfl", None)
    if dfl is not None:
        out.extend(m for m in dfl.modules() if isinstance(m, nn.Conv2d))
    c2psa = _c2psa_type()
    for m in model.modules():
        if isinstance(m, c2psa):
            out.append(m)
            out.extend(m.modules())
    return out


def is_depthwise(m: nn.Module) -> bool:
    return isinstance(m, nn.Conv2d) and m.groups > 1 and m.groups == m.in_channels == m.out_channels


# ---------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------


@dataclass
class GroupHandle:
    """What Torch-Pruning needs to rebuild (and remove channels from) one group."""

    dg: tp.DependencyGraph
    root: nn.Module
    root_fn: object  # the root's out-channel pruning function


@dataclass
class ChannelGroup:
    """One coupled channel group.

    ``producers``: ``(module_name, kind, index_map)`` with ``kind`` in ``conv``,
    ``dwconv`` (a depthwise convolution: its input side is the same group, so it is a
    producer and never a consumer) and ``bn``. ``consumers``: ``(module_name,
    index_map)``, always convolutions (for C2PSA, its ``cv1.conv``).
    """

    gid: int
    region: str
    n: int
    root: str
    producers: list[tuple[str, str, list[list[int]]]]
    consumers: list[tuple[str, list[list[int]]]]
    handle: GroupHandle = field(repr=False)

    # -- views -------------------------------------------------------------

    def conv_producers(self) -> list[str]:
        return [name for name, kind, _ in self.producers if kind in ("conv", "dwconv")]

    def bn_of(self, conv_name: str) -> str | None:
        """The BatchNorm that follows a producer convolution in its Ultralytics Conv block."""
        if conv_name.endswith(".conv"):
            bn = conv_name[: -len("conv")] + "bn"
            if any(name == bn for name, kind, _ in self.producers if kind == "bn"):
                return bn
        return None

    def producer_map(self, name: str) -> list[list[int]]:
        for pname, _, imap in self.producers:
            if pname == name:
                return imap
        raise KeyError(name)

    @property
    def kinds(self) -> set[str]:
        """Structural kinds of this group (a group can have several)."""
        kinds: set[str] = set()
        modules = dict(self.handle.dg.model.named_modules())
        convs = [n for n, k, _ in self.producers if k == "conv"]
        if any(k == "dwconv" for _, k, _ in self.producers):
            kinds.add("depthwise")
        if len(convs) >= 2:
            kinds.add("residual")
        if self.region == "head":
            kinds.add("head")
        from ultralytics.nn.modules.block import SPPF

        for name, imap in self.consumers:
            copies = len(imap[0]) if imap else 0
            width = modules[name].in_channels
            if copies == 4 and isinstance(layers(self.handle.dg.model)[layer_index(name)], SPPF):
                kinds.add("sppf")
            elif width != self.n or copies > 1:
                kinds.add("concat")
        if not kinds:
            kinds.add("plain")
        return kinds

    # -- refresh -------------------------------------------------------------

    def tp_group(self, idxs: list[int] | None = None):
        """The Torch-Pruning group with the current widths (all channels by default)."""
        h = self.handle
        if idxs is None:
            idxs = list(range(h.dg.get_out_channels(h.root)))
        return h.dg.get_pruning_group(h.root, h.root_fn, idxs)

    def refresh(self) -> ChannelGroup:
        """A new snapshot of this group with index maps for the current model widths.

        Removing channels of one group shifts the consumer indices of other groups (for
        example the slices of a concat), so the engine refreshes before each change.
        """
        producers, consumers, n = _describe(self.handle.dg, self.tp_group())
        return ChannelGroup(self.gid, self.region, n, self.root, producers, consumers, self.handle)


def _describe(dg: tp.DependencyGraph, group) -> tuple[list, list, int]:
    """Producers, consumers and size of a full-index Torch-Pruning group."""
    names = dg._module2name
    c2psa = _c2psa_type()
    root_idxs = group[0].root_idxs
    n = len(set(root_idxs))
    maps: dict[tuple[str, str], dict[int, set[int]]] = {}
    order: list[tuple[str, str]] = []
    for item in group:
        dep, idxs, ridx = item.dep, item.idxs, item.root_idxs
        mod = dep.target.module
        if isinstance(mod, c2psa):
            key = (names[mod.cv1.conv], "consumer")
        elif isinstance(mod, nn.BatchNorm2d):
            key = (names[mod], "bn")
        elif is_depthwise(mod):
            key = (names[mod], "dwconv")
        elif isinstance(mod, nn.Conv2d):
            if dg.is_out_channel_pruning_fn(dep.handler):
                key = (names[mod], "conv")
            elif dg.is_in_channel_pruning_fn(dep.handler):
                if mod.groups != 1:
                    raise NotImplementedError(f"Grouped consumer convolution {names[mod]}.")
                key = (names[mod], "consumer")
            else:
                raise RuntimeError(f"Unknown pruning function on {names[mod]}.")
        elif isinstance(mod, nn.Module) and any(True for _ in mod.parameters(recurse=False)):
            raise NotImplementedError(f"Layer type {type(mod).__name__} in a channel group.")
        else:
            continue  # concat, split, element-wise ops: no weights
        if key not in maps:
            maps[key] = {}
            order.append(key)
        for i, r in zip(idxs, ridx, strict=True):
            maps[key].setdefault(int(r), set()).add(int(i))
    producers, consumers = [], []
    for key in order:
        name, kind = key
        m = maps[key]
        if sorted(m) != list(range(n)):
            raise RuntimeError(f"{name} does not cover every root channel of its group.")
        imap = [sorted(m[r]) for r in range(n)]
        if kind == "consumer":
            consumers.append((name, imap))
        else:
            if any(len(x) != 1 for x in imap):
                raise RuntimeError(f"Producer {name} has several channels per root channel.")
            producers.append((name, kind, imap))
    return producers, consumers, n


def build_dependency(model: nn.Module, imgsz: int = 640) -> tp.DependencyGraph:
    """A Torch-Pruning dependency graph of a split-free model, traced on one dummy image."""
    if any(type(m).__name__ in ("C2f", "C3k2") for m in model.modules()):
        raise ValueError("Convert the model with to_split_free first.")
    c2psa = _c2psa_type()
    p0 = next(model.parameters())
    x = torch.zeros(1, 3, imgsz, imgsz, dtype=p0.dtype, device=p0.device)
    was_training = model.training
    flags = [(p, p.requires_grad) for p in model.parameters()]
    patched = []
    for m in model.modules():
        if isinstance(m, c2psa):
            m.forward = _opaque_forward(m.forward)
            patched.append(m)
    try:
        for p, _ in flags:
            p.requires_grad_(True)
        with torch.enable_grad():
            dg = tp.DependencyGraph().build_dependency(
                model, x,
                output_transform=lambda out: [out[1]["boxes"], out[1]["scores"]],
                customized_pruners={c2psa: C2PSAPruner()},
                verbose=False,
            )  # fmt: skip
    finally:
        for m in patched:
            del m.forward  # back to the class forward
        for p, flag in flags:
            p.requires_grad_(flag)
        model.train(was_training)
    return dg


def build_groups(model: nn.Module, imgsz: int = 640) -> list[ChannelGroup]:
    """Every coupled channel group of a split-free model, protected layers excluded.

    The groups hold a dependency graph bound to ``model`` itself: the engine changes
    this model in place. Groups are sorted by their root layer.
    """
    dg = build_dependency(model, imgsz)
    protected = protected_layers(model)
    pid = {id(m) for m in protected}
    names = dg._module2name
    found = []
    for group in dg.get_all_groups(ignored_layers=protected, root_module_types=[nn.Conv2d]):
        root = group[0].dep.target.module
        root_fn = group[0].dep.handler
        producers, consumers, n = _describe(dg, group)
        for name, _, _ in producers:
            if id(dg.model.get_submodule(name)) in pid:
                raise RuntimeError(f"Protected layer {name} is a producer of a group.")
        first = min((name for name, k, _ in producers if k != "bn"), key=layer_index)
        found.append((names[root], first, producers, consumers, n, GroupHandle(dg, root, root_fn)))
    order = {name: i for i, (name, _) in enumerate(model.named_modules())}
    found.sort(key=lambda f: (layer_index(f[1]), order[f[0]]))
    return [
        ChannelGroup(gid, region_of(model, first), n, root, producers, consumers, handle)
        for gid, (root, first, producers, consumers, n, handle) in enumerate(found)
    ]


def keep_count(n: int, p: float) -> int:
    """Channels kept in a group of ``n`` at ratio ``p``: ``max(8, ceil((1 - p) n))``, at most n.

    The product is rounded to 9 decimals first, so ``(1 - 0.3) * 10`` gives 7, not 8.
    """
    if not 0.0 <= p < 1.0:
        raise ValueError(f"p must be in [0, 1), got {p}.")
    return min(n, max(8, math.ceil(round((1.0 - p) * n, 9))))
