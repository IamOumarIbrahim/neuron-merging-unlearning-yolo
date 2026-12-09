"""Evaluation and metrics (spec Section 11).

``nmu.eval.core`` holds the pure metric functions (numpy in, numbers out),
``nmu.eval.run`` the model runners. This module puts them together:

* ``evaluate(model, flip_id, ref_model, parts)`` returns one flat dictionary.
* ``efficiency(model)`` and ``latency(model, device)`` are the deployment numbers.

Parts and the keys they give:

==========  ================================================================
test        ``test_map``, ``test_map50``, ``test_ap_<class>``, ``test_ap50_<class>``
            (Ultralytics validation on the ``test`` view), ``val_map``,
            ``val_map50`` (same on ``val``), ``test_tcr_pair``,
            ``test_wrong_rate`` and ``test_boxes`` (raw predictions on test)
val         ``val_map``, ``val_map50`` only (for tuning without the test split)
forget      ``forget_blp``, ``forget_missed``, ``forget_boxes`` (raw predictions
            on the forget images), ``forget_map50_bad``, ``forget_map50_true``
control     ``mem_auc``, ``mem_forget_loss``, ``mem_control_loss``
agreement   ``agree_f1`` (needs ``ref_model``)
efficiency  ``params``, ``gflops`` (as stored), ``params_fused``, ``gflops_fused``,
            ``onnx_mb``, ``onnx_bytes``
latency     ``lat_gpu_ms``, ``lat_gpu_iqr_ms``, ``lat_gpu_util_pct``,
            ``lat_gpu_other_pct``, ``lat_gpu_busy``, ``lat_cpu_ms``,
            ``lat_cpu_iqr_ms``, ``lat_cpu_load1``
==========  ================================================================

``eval_seconds`` is always there. Parts that need a missing input (``forget``
and ``control`` without ``flip_id``, ``agreement`` without ``ref_model``) are
left out. Everything except the ``lat_`` keys and ``eval_seconds`` is repeatable
bit for bit.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from nmu import paths
from nmu.data import voc
from nmu.eval import core, run

PARTS = ("test", "val", "forget", "control", "agreement", "efficiency", "latency")
DEFAULT_PARTS = ("test", "forget", "control", "agreement")
# Agreement: predictions after NMS as a deployed model gives them.
AGREE_CONF, AGREE_IOU, AGREE_MAX_DET, MATCH_IOU = 0.25, 0.7, 300, 0.5
RAW_CHUNK = 256  # images per raw_predictions call (about 0.8 MB each)
LAT_RUNS, LAT_WARMUP, LAT_CPU_THREADS, BUSY_PCT = 300, 50, 4, 10.0


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def parse_parts(parts) -> tuple[str, ...]:
    """``"test,forget"`` or an iterable of names -> a checked tuple without repeats."""
    if isinstance(parts, str):
        parts = parts.split(",")
    out = tuple(dict.fromkeys(p.strip() for p in parts if p.strip()))
    unknown = [p for p in out if p not in PARTS]
    if unknown:
        raise ValueError(f"Unknown part(s) {unknown}. Known parts: {', '.join(PARTS)}.")
    return out


def ref_cache_dir() -> Path:
    """Where reference-model predictions are cached (under the data root)."""
    return paths.data_root() / "cache" / "eval_ref"


def save_metrics(metrics: dict, path: Path) -> None:
    """Write ``metrics`` as JSON (NaN is written as ``NaN``, which Python reads back)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(metrics, indent=2) + "\n")
    tmp.replace(path)


def format_table(metrics: dict) -> str:
    """A short two-column table. Per-class APs are left to the JSON file."""
    lines = []
    for key, value in metrics.items():
        if key.startswith(("test_ap_", "test_ap50_")):
            continue
        if isinstance(value, (bool, int)):
            text = str(value)
        elif isinstance(value, float) and math.isnan(value):
            text = "NaN"
        else:
            text = f"{value:.4f}"
        lines.append(f"{key:<20} {text:>12}")
    return "\n".join(lines)


def _view(view_id: str, limit: int | None) -> str:
    """The view itself, or (with ``limit``) a view of its first ``limit`` images and labels."""
    if limit is None:
        return view_id
    if limit < 1:
        raise ValueError("limit must be at least 1.")
    from nmu import views

    ids = run.view_image_ids(view_id)[:limit]
    name = f"{view_id}-first{limit}"
    labels = {i: run.view_labels(view_id, i) for i in ids}
    views.ensure_view(name, ids, labels, val_view=name)
    return name


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _sha256_module(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for key, value in module.state_dict().items():
        t = value.detach().cpu().contiguous()
        h.update(f"{key}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Raw-prediction passes
# ---------------------------------------------------------------------------


def _nms(boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Ultralytics NMS of one image's raw output: (n, 6) ``x1 y1 x2 y2 conf cls``."""
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import xyxy2xywh

    if len(boxes) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    pred = torch.cat([xyxy2xywh(torch.from_numpy(boxes)), torch.from_numpy(scores)], 1).T[None]
    out = non_max_suppression(
        pred, conf_thres=AGREE_CONF, iou_thres=AGREE_IOU, max_det=AGREE_MAX_DET,
        max_time_img=60.0,  # never cut NMS short: results must not depend on speed
    )[0]  # fmt: skip
    return out[:, :6].numpy().astype(np.float32)


def _raw_pass(
    net, image_ids: list[str], gt: dict | None, batch: int, want_dets: bool,
    imgsz: int = run.IMGSZ,
):  # fmt: skip
    """Raw predictions in chunks. Returns (matched scores per box, NMS detections per image).

    ``gt[image_id]`` holds normalised ``x y w h`` boxes. Each box gets the scores of
    its matched prediction, or a NaN row when nothing overlaps it at IoU >= 0.5.
    ``imgsz`` is for models trained at another size (tests); the metrics use 640.
    """
    rows, dets = [], []
    for start in range(0, len(image_ids), RAW_CHUNK):
        chunk = image_ids[start : start + RAW_CHUNK]
        raw = run.raw_predictions(net, chunk, batch=batch, imgsz=imgsz)
        if len(raw) != len(chunk):
            raise RuntimeError(f"raw_predictions gave {len(raw)} results for {len(chunk)} images.")
        for image_id, (boxes, scores) in zip(chunk, raw, strict=True):
            if gt is not None:
                lbox = run.gt_to_letterbox(gt[image_id], run.image_letterbox(image_id, imgsz))
                idx = core.match_boxes(lbox, boxes, scores, iou_thr=MATCH_IOU)
                matched = np.full((len(idx), scores.shape[1]), np.nan, dtype=np.float32)
                matched[idx >= 0] = scores[idx[idx >= 0]]
                rows.append(matched)
            if want_dets:
                dets.append(_nms(boxes, scores))
    n_cls = len(voc.CLASS_NAMES)
    matched_all = np.concatenate(rows) if rows else np.zeros((0, n_cls), dtype=np.float32)
    return matched_all, dets


def _box_table(view_id: str, image_ids: list[str]):
    """Per box of a view: image ID, box index, class, normalised box."""
    labels = {i: run.view_labels(view_id, i) for i in image_ids}
    image_col = np.array([i for i in image_ids for _ in range(len(labels[i]))], dtype=str)
    box_index = np.concatenate([np.arange(len(labels[i])) for i in image_ids] or [np.zeros(0)])
    cls = np.concatenate([labels[i][:, 0] for i in image_ids] or [np.zeros(0)]).astype(np.int64)
    return labels, image_col, box_index.astype(np.int64), cls


def _ref_dets(ref_model, view_id: str, batch: int) -> list[np.ndarray]:
    """The reference model's NMS detections on a view, cached by the model's SHA-256."""
    import ultralytics

    ids = run.view_image_ids(view_id)
    if isinstance(ref_model, (str, Path)):
        key = _sha256_file(Path(ref_model))
    else:
        key = _sha256_module(run.as_module(ref_model))
    settings = {
        "ids": ids, "imgsz": run.IMGSZ, "conf": AGREE_CONF, "iou": AGREE_IOU,
        "max_det": AGREE_MAX_DET, "ultralytics": ultralytics.__version__,
    }  # fmt: skip
    tag = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    path = ref_cache_dir() / f"{key}-{tag}.npz"
    cached = _load_dets(path, ids) if path.is_file() else None
    if cached is not None:
        return cached
    _, dets = _raw_pass(run.as_module(ref_model), ids, None, batch, want_dets=True)
    _save_dets(path, ids, dets)
    return dets


def _save_dets(path: Path, ids: list[str], dets: list[np.ndarray]) -> None:
    """Detections of all images as one array plus offsets, written atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(
        tmp,
        image_ids=np.array(ids, dtype=str),
        dets=np.concatenate(dets) if dets else np.zeros((0, 6), np.float32),
        off=np.r_[0, np.cumsum([len(d) for d in dets])].astype(np.int64),
    )
    tmp.replace(path)


def _load_dets(path: Path, ids: list[str]) -> list[np.ndarray] | None:
    """The cached detections per image, or None if the file holds other images."""
    with np.load(path) as f:
        if f["image_ids"].tolist() != ids:
            return None
        dets, off = f["dets"], f["off"]  # each f[...] access decompresses: read once
    return [dets[off[k] : off[k + 1]] for k in range(len(ids))]


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------


def _map_part(net, prefix: str, view_id: str, batch: int, stats: Path | None, per_class: bool):
    res = run.ultra_val(net, view_id, save_stats=stats, batch=batch)
    out = {f"{prefix}_map": res["map"], f"{prefix}_map50": res["map50"]}
    if per_class:
        for name in voc.CLASS_NAMES:
            out[f"{prefix}_ap_{name}"] = res[f"ap_{name}"]
        for name in voc.CLASS_NAMES:
            out[f"{prefix}_ap50_{name}"] = res[f"ap50_{name}"]
    return out


def _forget_part(net, flip_id: str, limit: int | None, batch: int):
    """BLP and missed share on the forget boxes, and the two forget-set mAP50 values."""
    true_view = _view(f"forget_true_{flip_id}", limit)
    bad_view = _view(f"forget_bad_{flip_id}", limit)
    ids = run.view_image_ids(true_view)
    if run.view_image_ids(bad_view) != ids:
        raise ValueError(f"{true_view} and {bad_view} hold different images.")
    true, image_col, box_index, cls_true = _box_table(true_view, ids)
    bad, _, _, cls_bad = _box_table(bad_view, ids)
    for i in ids:
        if (
            true[i].shape != bad[i].shape
            or np.abs(true[i][:, 1:] - bad[i][:, 1:]).max(initial=0) > 1e-5
        ):
            raise ValueError(f"{i}: the boxes of {true_view} and {bad_view} differ.")
    scores, _ = _raw_pass(net, ids, {i: true[i][:, 1:] for i in ids}, batch, want_dets=False)
    hit = ~np.isnan(scores).any(axis=1)
    out = {
        "forget_blp": core.preference_share(scores[hit], cls_bad[hit], cls_true[hit]),
        "forget_missed": float(np.mean(~hit)) if len(hit) else float("nan"),
        "forget_boxes": len(hit),
        "forget_map50_bad": run.ultra_val(net, bad_view, batch=batch)["map50"],
        "forget_map50_true": run.ultra_val(net, true_view, batch=batch)["map50"],
    }
    arrays = {
        "forget_scores": scores, "forget_cls_true": cls_true, "forget_cls_bad": cls_bad,
        "forget_image_id": image_col, "forget_box_index": box_index,
    }  # fmt: skip
    return out, arrays


def _test_raw_part(net, test_view: str, batch: int, want_tcr: bool, want_dets: bool):
    """TCR and wrong-class rate on the test boxes, and the NMS detections for agreement."""
    ids = run.view_image_ids(test_view)
    labels, image_col, box_index, cls_true = _box_table(test_view, ids)
    gt = {i: labels[i][:, 1:] for i in ids} if want_tcr else None
    scores, dets = _raw_pass(net, ids, gt, batch, want_dets=want_dets)
    if not want_tcr:
        return {}, {}, dets
    from nmu import flips

    partner_map = flips.load_partner_map()
    partner = np.array([partner_map[int(c)] for c in cls_true], dtype=np.int64)
    hit = ~np.isnan(scores).any(axis=1)
    out = {
        "test_tcr_pair": core.preference_share(scores[hit], partner[hit], cls_true[hit]),
        "test_wrong_rate": core.wrong_share(scores[hit], cls_true[hit]),
        "test_boxes": len(hit),
    }
    arrays = {
        "test_scores": scores, "test_cls_true": cls_true, "test_cls_partner": partner,
        "test_image_id": image_col, "test_box_index": box_index,
    }  # fmt: skip
    return out, arrays, dets


def _control_part(net, flip_id: str, limit: int | None, batch: int):
    from nmu import flips

    flip_type, _, seed = flips.parse_flip_id(flip_id)
    forget = run.per_image_losses(net, _view(f"forget_bad_{flip_id}", limit), batch=batch)
    control = run.per_image_losses(net, _view(f"control_{flip_type}_s{seed}", limit), batch=batch)
    return {
        "mem_auc": core.auc_from_losses(forget, control),
        "mem_forget_loss": float(np.mean(forget)),
        "mem_control_loss": float(np.mean(control)),
    }


# ---------------------------------------------------------------------------
# Efficiency and latency
# ---------------------------------------------------------------------------


def _export_onnx(net: torch.nn.Module, folder: Path) -> Path:
    """ONNX export with Ultralytics: FP32, opset 17, static 1 x 3 x 640 x 640."""
    run.ultralytics_ready()
    from ultralytics import YOLO

    ckpt = Path(folder) / "model.pt"
    torch.save({"model": deepcopy(net).float().cpu().eval(), "train_args": {}}, ckpt)
    out = YOLO(ckpt).export(
        format="onnx", opset=17, imgsz=run.IMGSZ, dynamic=False, simplify=False, batch=1,
        device="cpu", verbose=False,
    )  # fmt: skip
    return Path(out)


def _efficiency(net: torch.nn.Module, onnx_path: Path) -> dict:
    from ultralytics.utils.torch_utils import get_flops

    stored = deepcopy(net).float().eval().cpu()
    params = sum(p.numel() for p in stored.parameters())
    gflops = get_flops(stored, run.IMGSZ)
    fused = stored.fuse(verbose=False) if hasattr(stored, "fuse") else stored
    size = Path(onnx_path).stat().st_size
    return {
        "params": int(params),
        "gflops": float(gflops),
        "params_fused": int(sum(p.numel() for p in fused.parameters())),
        "gflops_fused": float(get_flops(fused, run.IMGSZ)),
        "onnx_mb": size / 1e6,
        "onnx_bytes": int(size),
    }


def efficiency(model) -> dict:
    """Parameters and GFLOPs at 640 x 640 (Ultralytics' helper), as stored and after
    Conv-BN fusing, and the size of the FP32 ONNX export (``onnx_mb`` = bytes / 1e6)."""
    net = run.as_module(model)
    with tempfile.TemporaryDirectory() as tmp:
        return _efficiency(net, _export_onnx(net, Path(tmp)))


def gpu_load(window_s: float = 1.0) -> dict:
    """GPU use by other processes, from NVML, before a latency measurement.

    Waits ``window_s`` (so this process's own work has stopped), then reads the
    device utilisation and the per-process SM utilisation of the last
    ``window_s``. ``lat_gpu_busy`` is True when another process used more than
    10% (when per-process numbers are not supported: when the device did).
    """
    import pynvml

    time.sleep(window_s)
    since = int((time.time() - window_s) * 1e6)
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return {"lat_gpu_util_pct": float("nan"), "lat_gpu_other_pct": float("nan"),
                "lat_gpu_busy": False}  # fmt: skip
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        util = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        try:
            per_pid = defaultdict(list)
            for s in pynvml.nvmlDeviceGetProcessUtilization(handle, since):
                if s.pid != os.getpid():
                    per_pid[s.pid].append(s.smUtil)
            other = max((float(np.mean(v)) for v in per_pid.values()), default=0.0)
        except pynvml.NVMLError as exc:
            other = 0.0 if exc.value == pynvml.NVML_ERROR_NOT_FOUND else util
    finally:
        pynvml.nvmlShutdown()
    return {"lat_gpu_util_pct": util, "lat_gpu_other_pct": other, "lat_gpu_busy": other > BUSY_PCT}


def _timed(fn, runs: int, warmup: int) -> tuple[float, float]:
    """Median and interquartile range (ms) of ``runs`` calls after ``warmup`` calls."""
    times = []
    for i in range(warmup + runs):
        t = time.perf_counter()
        fn()
        if i >= warmup:
            times.append((time.perf_counter() - t) * 1e3)
    q1, med, q3 = np.percentile(times, [25, 50, 75])
    return float(med), float(q3 - q1)


def _latency_gpu(net: torch.nn.Module, runs: int, warmup: int) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU latency needs CUDA.")
    load = gpu_load()
    dev = torch.device("cuda:0")
    m = deepcopy(net).float().eval()
    m = (m.fuse(verbose=False) if hasattr(m, "fuse") else m).half().to(dev)
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(1, 3, run.IMGSZ, run.IMGSZ, generator=gen).half().to(dev)

    def once():
        torch.cuda.synchronize(dev)
        m(x)
        torch.cuda.synchronize(dev)

    with torch.inference_mode():
        med, iqr = _timed(once, runs, warmup)
    return {"lat_gpu_ms": med, "lat_gpu_iqr_ms": iqr, **load}


def _latency_cpu(onnx_path: Path, runs: int, warmup: int) -> dict:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = LAT_CPU_THREADS
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.random.default_rng(0).random((1, 3, run.IMGSZ, run.IMGSZ), dtype=np.float32)
    load1 = os.getloadavg()[0]
    med, iqr = _timed(lambda: sess.run(None, {name: x}), runs, warmup)
    return {"lat_cpu_ms": med, "lat_cpu_iqr_ms": iqr, "lat_cpu_load1": float(load1)}


def latency(model, device: str, runs: int = LAT_RUNS, warmup: int = LAT_WARMUP) -> dict:
    """Forward-pass latency, batch 1, 640 x 640, no NMS: median and IQR of ``runs`` runs.

    ``"gpu"``: PyTorch FP16 (Conv-BN fused), ``torch.cuda.synchronize()`` around
    each run, plus the GPU load by other processes before the start (``gpu_load``).
    ``"cpu"``: ONNX Runtime FP32 on the CPU, 4 threads, plus the 1-minute load average.
    """
    if device not in ("gpu", "cpu"):
        raise ValueError(f"device must be 'gpu' or 'cpu', not {device!r}.")
    net = run.as_module(model)
    if device == "gpu":
        return _latency_gpu(net, runs, warmup)
    with tempfile.TemporaryDirectory() as tmp:
        return _latency_cpu(_export_onnx(net, Path(tmp)), runs, warmup)


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------


def evaluate(
    model,
    flip_id: str | None,
    ref_model=None,
    parts=DEFAULT_PARTS,
    *,
    out_dir: Path | None = None,
    batch: int = 32,
    limit: int | None = None,
) -> dict[str, float]:
    """Evaluate ``model`` (a ``.pt`` path or an ``nn.Module``) and return one flat dict.

    ``flip_id`` names the flip set for the ``forget`` and ``control`` parts.
    ``ref_model`` (path or module, normally the retraining model) is needed for
    ``agreement``; its test predictions are cached by its SHA-256. With
    ``out_dir``, ``test_stats.npz`` (Ultralytics' per-image statistics of the
    test split, for ``run.bootstrap_map``) and ``boxes.npz`` (per forget and test
    box: matched scores, NaN when missed, true class, bad or partner class, image
    ID, box index) are written there. ``batch`` is the GPU batch size, ``limit``
    keeps only the first images of every view (quick checks; never for results).
    The model is never changed.
    """
    parts = parse_parts(parts)
    start = time.perf_counter()
    net = run.as_module(model)
    out_dir = Path(out_dir) if out_dir is not None else None
    metrics: dict = {}
    arrays: dict = {}

    want_test = "test" in parts
    want_agree = "agreement" in parts and ref_model is not None
    if want_test:
        stats = out_dir / "test_stats.npz" if out_dir else None
        metrics.update(_map_part(net, "test", _view("test", limit), batch, stats, per_class=True))
    if want_test or "val" in parts:
        metrics.update(_map_part(net, "val", _view("val", limit), batch, None, per_class=False))
    if flip_id is not None and "forget" in parts:
        out, more = _forget_part(net, flip_id, limit, batch)
        metrics.update(out)
        arrays.update(more)
    if want_test or want_agree:
        test_view = _view("test", limit)
        out, more, dets = _test_raw_part(net, test_view, batch, want_test, want_agree)
        metrics.update(out)
        arrays.update(more)
        if want_agree:
            metrics["agree_f1"] = core.agreement_f1(dets, _ref_dets(ref_model, test_view, batch))
    if flip_id is not None and "control" in parts:
        metrics.update(_control_part(net, flip_id, limit, batch))
    if "efficiency" in parts or "latency" in parts:
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_onnx(net, Path(tmp))
            if "efficiency" in parts:
                metrics.update(_efficiency(net, onnx_path))
            if "latency" in parts:
                if torch.cuda.is_available():
                    metrics.update(_latency_gpu(net, LAT_RUNS, LAT_WARMUP))
                metrics.update(_latency_cpu(onnx_path, LAT_RUNS, LAT_WARMUP))
    if out_dir is not None and arrays:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / "boxes.npz", **arrays)
    metrics["eval_seconds"] = time.perf_counter() - start
    return metrics
