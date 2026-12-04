"""Complete log of one training run, including GPU energy.

``RunLog`` is a context manager. Each ``with`` block is one *segment* (one start
of the job). A resumed run appends a segment, so wall time and energy add up.
While a segment runs, ``run_log.json`` is rewritten every few seconds, so a job
that is killed (reboot, power cut) still leaves its wall time and energy. The
next start marks that segment ``interrupted``.

Energy comes from the NVML energy counter. If the counter is missing, or it
goes backwards (wrap or reset), the power is sampled once per second and
integrated. Energy is never negative.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import subprocess
import threading
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Self

from nmu import paths

_J_PER_KWH = 3.6e6
_HEARTBEAT_S = 10.0
_TRANSFER = re.compile(r"Transferred (\d+)/(\d+) items")
_nvml_ready: bool | None = None


def _nvml_error() -> type[BaseException]:
    """The NVML error class (a class that never matches if ``pynvml`` is missing)."""
    try:
        from pynvml import NVMLError

        return NVMLError
    except ImportError:
        return ImportError


def _nvml():
    """The ``pynvml`` module with NVML started, or None if it does not work."""
    global _nvml_ready
    if _nvml_ready is False:
        return None
    try:
        import pynvml

        if _nvml_ready is None:
            pynvml.nvmlInit()
            _nvml_ready = True
        return pynvml
    except (ImportError, OSError, _nvml_error()):
        _nvml_ready = False
        return None


def gpu_energy_counter() -> float | None:
    """Total GPU energy since driver load, in kWh (NVML, millijoules), or None."""
    nv = _nvml()
    if nv is None:
        return None
    try:
        handle = nv.nvmlDeviceGetHandleByIndex(0)
        return nv.nvmlDeviceGetTotalEnergyConsumption(handle) / 1000.0 / _J_PER_KWH
    except _nvml_error():
        return None


_samples_seen = 0


def _gpu_power_w() -> float | None:
    """GPU power in watts, or None.

    Uses the NVML power reading. Some GPUs (this project's laptop GPU) refuse it
    but still give the NVML power sample buffer (about 50 samples per second). Then
    the answer is the mean of the samples that came after the last call.
    """
    global _samples_seen
    nv = _nvml()
    if nv is None:
        return None
    handle = nv.nvmlDeviceGetHandleByIndex(0)
    try:
        return nv.nvmlDeviceGetPowerUsage(handle) / 1000.0
    except _nvml_error():
        pass  # not supported: try the sample buffer
    try:
        _, samples = nv.nvmlDeviceGetSamples(handle, nv.NVML_TOTAL_POWER_SAMPLES, _samples_seen)
    except _nvml_error():
        return None
    if not samples:
        return None
    _samples_seen = max(s.timeStamp for s in samples)
    return sum(s.sampleValue.uiVal for s in samples) / len(samples) / 1000.0


class _PowerSampler(threading.Thread):
    """Integrates sampled power (one sample per second) into kWh (rectangle rule)."""

    def __init__(self, on_tick=None):
        super().__init__(daemon=True)
        self._stop_event = threading.Event()
        self._on_tick = on_tick
        self.joules = 0.0
        self.samples = 0
        self._last: float | None = None

    def _sample(self) -> None:
        power = _gpu_power_w()
        if power is None or power < 0:
            return
        now = time.monotonic()
        if self._last is not None:
            self.joules += power * (now - self._last)  # power is the mean since the last sample
        self._last = now
        self.samples += 1

    def run(self) -> None:
        self._sample()
        while not self._stop_event.wait(1.0):
            self._sample()
            if self._on_tick is not None:
                self._on_tick()

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=5)
        self._sample()  # closing sample

    @property
    def kwh(self) -> float | None:
        return self.joules / _J_PER_KWH if self.samples >= 2 else None


class _TransferCatcher(logging.Handler):
    """Remembers the "Transferred X/Y items" line of the Ultralytics log."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.found: dict[str, int] | None = None

    def emit(self, record: logging.LogRecord) -> None:
        try:
            match = _TRANSFER.search(record.getMessage())
        except (TypeError, ValueError):
            return
        if match:
            self.found = {"transferred": int(match[1]), "total": int(match[2])}


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            check=False,
            cwd=paths.repo_root(),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def environment_info() -> dict:
    """GPU, driver and package versions. No host name, no personal path."""
    info: dict = {"gpu_name": None, "driver_version": None}
    nv = _nvml()
    if nv is not None:
        try:
            name = nv.nvmlDeviceGetName(nv.nvmlDeviceGetHandleByIndex(0))
            info["gpu_name"] = name.decode() if isinstance(name, bytes) else name
            driver = nv.nvmlSystemGetDriverVersion()
            info["driver_version"] = driver.decode() if isinstance(driver, bytes) else driver
        except _nvml_error() as exc:
            info["nvml_error"] = str(exc)
    import torch

    info["cuda_version"] = torch.version.cuda
    info["torch_version"] = torch.__version__
    info["ultralytics_version"] = _version("ultralytics")
    info["nmu_version"] = _version("nmu")
    info["python_version"] = platform.python_version()
    return info


def _scrub(text: str) -> str:
    """Replace the data root, the repository root and the home folder by short names."""
    pairs = []
    try:
        pairs.append((str(paths.data_root()), "$NM_DATA_ROOT"))
    except RuntimeError:
        pass
    pairs += [(str(paths.repo_root()), "$REPO"), (str(Path.home()), "~")]
    for real, name in sorted(pairs, key=lambda p: -len(p[0])):
        text = text.replace(real, name)
    return text


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class RunLog:
    """Context manager: one segment of ``<run_dir>/run_log.json``."""

    def __init__(self, run_dir: Path, config: dict):
        self.run_dir = Path(run_dir)
        self.config = dict(config)
        self.path = self.run_dir / "run_log.json"
        self._lock = threading.Lock()
        self._catcher = _TransferCatcher()
        self._last_beat = 0.0

    # --- file handling -------------------------------------------------
    def _load(self) -> dict:
        if self.path.is_file():
            try:
                return json.loads(self.path.read_text())
            except (OSError, ValueError):
                pass
        return {}

    def _write(self, log: dict) -> None:
        text = _scrub(json.dumps(log, indent=2, default=str))
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(text)
        os.replace(tmp, self.path)

    def _segment_numbers(self) -> tuple[float, float | None]:
        wall = time.monotonic() - self._t0
        counter = None
        if self._e0 is not None:
            end = gpu_energy_counter()
            if end is not None and end >= self._e0:
                counter = end - self._e0
        energy = counter if counter is not None else self._sampler.kwh
        return wall, energy

    def _update(self, status: str, final: bool = False) -> None:
        with self._lock:
            wall, energy = self._segment_numbers()
            self._segment.update(
                wall_s=round(wall, 3),
                energy_kwh=None if energy is None else max(0.0, energy),
                status=status,
            )
            if final:
                self._segment["end"] = _now()
            self._log["segments"] = self._old + [self._segment]
            self._log["transfer"] = self._catcher.found or self._log.get("transfer")
            self._totals()
            self._write(self._log)

    def _totals(self) -> None:
        segs = self._log["segments"]
        self._log["wall_s_total"] = round(sum(s.get("wall_s") or 0.0 for s in segs), 3)
        energies = [s.get("energy_kwh") for s in segs]
        known = [e for e in energies if e is not None]
        self._log["energy_kwh_total"] = sum(known) if known else None

    def _beat(self) -> None:
        if time.monotonic() - self._last_beat >= _HEARTBEAT_S:
            self._last_beat = time.monotonic()
            self._update("running")

    # --- context manager -----------------------------------------------
    def __enter__(self) -> Self:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        log = self._load()
        old = log.get("segments", [])
        for seg in old:
            if seg.get("status") == "running":  # the earlier job was killed
                seg["status"] = "interrupted"
        git_dirty = _git("status", "--porcelain", "--untracked-files=no")
        log.update(
            run_id=self.config.get("run_id", self.run_dir.name),
            config=self.config,
            seed=self.config.get("seed"),
            git_commit=_git("rev-parse", "HEAD") or "unknown",
            git_dirty=None if git_dirty is None else bool(git_dirty),
            **environment_info(),
        )
        log.setdefault("transfer", None)
        self._log, self._old = log, old
        self._segment = {
            "start": _now(), "end": None, "wall_s": 0.0, "energy_kwh": None, "status": "running",
        }  # fmt: skip
        self._e0 = gpu_energy_counter()
        self._t0 = time.monotonic()
        self._sampler = _PowerSampler(on_tick=self._beat)
        logging.getLogger("ultralytics").addHandler(self._catcher)
        self._sampler.start()
        self._last_beat = time.monotonic()
        self._update("running")
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._sampler.stop()
        logging.getLogger("ultralytics").removeHandler(self._catcher)
        self._update("ok" if exc_type is None else "failed", final=True)
        return False
