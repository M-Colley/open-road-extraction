"""Environment report, run provenance, and the throughput benchmark behind `orx env --benchmark`."""

from __future__ import annotations

import contextlib
import gc
import importlib.metadata as md
import logging
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import psutil
import torch

from orx.paths import data_dir, repo_root, runs_dir

log = logging.getLogger(__name__)
PACKAGES = (
    "torch",
    "torchvision",
    "lightning",
    "segmentation-models-pytorch",
    "timm",
    "monai",
    "numpy",
    "rasterio",
    "pyproj",
    "shapely",
    "geopandas",
)


def cpu_name() -> str:
    system = platform.system()
    try:
        if system == "Windows":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if system == "Darwin":
            cmd = ["sysctl", "-n", "machdep.cpu.brand_string"]
            return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or "unknown"


CODE_PATHS = ("src/", "configs/", "pyproject.toml", "uv.lock")


def git_state() -> dict:
    """Commit, whether the tree has changes, and the changed paths that can affect a run."""

    def git(*args: str) -> str:
        cmd = ["git", *args]
        return subprocess.run(
            cmd, cwd=repo_root(), capture_output=True, text=True, check=True
        ).stdout

    try:
        changed = [line[3:] for line in git("status", "--porcelain").splitlines() if line.strip()]
        return {
            "git_commit": git("rev-parse", "HEAD").strip(),
            "git_dirty": bool(changed),
            "git_dirty_code": [p for p in changed if p.startswith(CODE_PATHS)],
        }
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None, "git_dirty_code": None}


def package_versions() -> dict:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    return versions


def devices() -> list[dict]:
    if not torch.cuda.is_available():
        return []
    out = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        out.append(
            {
                "index": i,
                "name": p.name,
                "memory_gb": round(p.total_memory / 2**30, 1),
                "capability": f"{p.major}.{p.minor}",
            }
        )
    return out


def free_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return round(shutil.disk_usage(p).free / 2**30, 1)


def collect_env() -> dict:
    import pyproj
    import rasterio

    # An empty CUDA_VISIBLE_DEVICES on Windows hides the GPUs from device_count only.
    cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu_name(),
        "cpu_logical": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "cuda_available": cuda,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "bf16_supported": bool(cuda and torch.cuda.is_bf16_supported()),
        "mps_available": torch.backends.mps.is_available(),
        "devices": devices(),
        "gdal": rasterio.__gdal_version__,
        "proj": pyproj.proj_version_str,
        "packages": package_versions(),
        "data_free_gb": free_gb(data_dir()),
        "runs_free_gb": free_gb(runs_dir()),
    }


def provenance() -> dict:
    """Facts stored with every run."""
    dev = devices()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": dev[0]["name"] if dev else cpu_name(),
        "packages": package_versions(),
        **git_state(),
    }


def limit_cuda_memory(fraction: float = 0.85) -> None:
    """Cap the CUDA caching allocator at a fraction of the device memory that is free now.

    Without the cap, the Windows driver spills into shared system memory instead of raising an
    out-of-memory error. Training then slows by orders of magnitude without any error. Free memory
    comes from NVML because cudaMemGetInfo under Windows WDDM ignores memory held by other
    processes. Processes that allocate GPU memory later can still trigger the spill.
    """
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            with contextlib.suppress(ModuleNotFoundError, RuntimeError):
                free = min(free, total - torch.cuda.device_memory_used(i))
            torch.cuda.set_per_process_memory_fraction(fraction * free / total, i)


def free_cuda_memory() -> None:
    """Collect reference cycles and return cached CUDA blocks to the driver.

    Lightning modules sit in reference cycles. Their GPU memory stays allocated after a run or an
    evaluation returns, until the cyclic garbage collector runs. A failed CUDA call can leave an
    error that every later CUDA call of the process raises again. That error is logged here, so the
    caller can record its failed step and continue.
    """
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except RuntimeError as e:  # torch.AcceleratorError is a RuntimeError
            log.error("this process can no longer use the GPU: %s", e)


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _bench_one(
    cfg, dev: torch.device, amp: bool, crop: int, bs: int, steps: int, warmup: int
) -> dict:
    from orx.losses import RoadLoss
    from orx.models.factory import build_model, count_parameters

    model = build_model(cfg).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = RoadLoss()
    x = torch.randn(bs, 3, crop, crop, device=dev)
    y = (torch.rand(bs, 1, crop, crop, device=dev) > 0.9).float()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    def timed(step_fn) -> float:
        for i in range(warmup + steps):
            if i == warmup:
                _sync(dev)
                t0 = time.perf_counter()
            step_fn()
        _sync(dev)
        return (time.perf_counter() - t0) / steps

    def train_step() -> None:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            loss, _ = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    def infer_step() -> None:
        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            model(x)

    train_s = timed(train_step)
    peak = torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else float("nan")
    model.eval()
    infer_s = timed(infer_step)
    return {
        "params_m": round(count_parameters(model) / 1e6, 1),
        "batch": bs,
        "train_step_s": round(train_s, 4),
        "train_img_s": round(bs / train_s, 2),
        "infer_img_s": round(bs / infer_s, 2),
        "peak_train_mem_gb": round(peak, 2),
    }


def benchmark(
    models: list[str],
    crop: int = 512,
    batch_size: int = 8,
    steps: int = 20,
    warmup: int = 5,
    device: str | None = None,
    gsd_m: float = 0.6,
    mem_fraction: float = 0.85,
) -> list[dict]:
    """Time training and inference steps on random tensors with random weights.

    On out-of-memory the batch size halves until one step fits.
    """
    from orx.config import load_model_config

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.backends.cudnn.benchmark = dev.type == "cuda"
    torch.set_float32_matmul_precision("high")
    limit_cuda_memory(mem_fraction)
    km2_per_img = (crop * gsd_m) ** 2 / 1e6
    rows = []
    for name in models:
        cfg = load_model_config(name)
        cfg.weights = None
        row = {
            "model": name,
            "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else cpu_name(),
            "precision": "bf16-mixed" if amp else "fp32",
            "crop": crop,
        }
        bs = batch_size
        while bs >= 1:
            try:
                row |= _bench_one(cfg, dev, amp, crop, bs, steps, warmup)
                row["infer_km2_h"] = round(row["infer_img_s"] * km2_per_img * 3600, 1)
                break
            except torch.OutOfMemoryError:
                bs //= 2
            finally:
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
        else:
            row["error"] = "out of memory at batch size 1"
        rows.append(row)
    return rows
