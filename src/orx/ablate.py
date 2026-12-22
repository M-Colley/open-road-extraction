"""`orx ablate --matrix <name>`: train and evaluate every experiment and seed of a matrix file.

A matrix file in `configs/matrix/` lists `experiments` and `seeds`. An entry `{exp: <name>, seeds:
[...]}` runs only those of the matrix seeds, and `extends: <matrix>` merges the file over another
matrix file. The `labels` stage writes the label sets of a matrix with a `labels` section
(`orx.data.label_errors`). Training runs seed by seed, so the first seed of every experiment
finishes first. Each training run has its own process (`isolated`), so a CUDA error that leaves a
process without the GPU ends with its run. Evaluation covers the targets in `eval_targets` of the
matrix that an experiment has in its `eval.targets`, or else every target in `eval.targets`. The
`threshold` stage, for a matrix with a `threshold` section, tunes the threshold of every run on its
validation tiles (`orx.evaluate.tune_threshold`) and evaluates the same targets with it. The section
names the checkpoint (`ckpt`) and the tag of the outputs (`tag`). The `m7` stage tunes the graph
post-processing of the experiments listed under `m7` on validation APLS over all seeds
(`orx.evaluate.tune_graph`) and evaluates every target with the tuned settings (outputs tagged
`m7`). A matrix may set another grid of the same thresholds (`m7_grid`) and another tag and file
prefix (`m7_tag`). The `missing` stage runs E-A6 on the runs of a matrix with a `missing` section
(`orx.conflate`). The `width` stage measures the local width of the predicted roads for a matrix
with a `width` section (`orx.width`), and the `offsets` stage measures the spread of the training
labels and the predictions around the road centers for a matrix with an `offsets` section
(`orx.offsets`). The `lanes` and `export` stages run E-B6 for a matrix with `lanes` and `export`
sections (`orx.lanes`, `orx.export`), and `carla` checks the export in CARLA (`orx.carla_check`).
`zeroshot` runs E-B5 (`orx.zeroshot`) for a matrix with a `zeroshot` section. The train and eval
stages skip experiments with `zeroshot: true`. Finished runs and evaluations are skipped, and an
interrupted run resumes from its last checkpoint. A failed step is logged and the batch continues.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from orx.config import load_config
from orx.envinfo import free_cuda_memory
from orx.paths import configs_dir

log = logging.getLogger(__name__)
STAGES = ("labels", "train", "eval", "zeroshot", "threshold", "m7", "missing", "width")
STAGES += ("offsets", "lanes", "export", "carla")
stuck: list = []  # the processes of `isolated` that did not exit in time


def load_matrix(name: str | Path) -> DictConfig:
    path = Path(name)
    if not path.is_file():
        path = configs_dir() / "matrix" / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"matrix file not found: {name}")
    m = OmegaConf.load(path)
    if m.get("extends"):
        base = load_matrix(m.pop("extends"))
        base.pop("name")
        m = OmegaConf.merge(base, m)
    if not m.get("name"):
        m.name = path.stem
    return m


def runs(m: DictConfig) -> list[tuple[str, int]]:
    """(experiment, seed) pairs, seed by seed."""
    out = []
    for seed in (int(s) for s in m.seeds):
        for e in m.experiments:
            if isinstance(e, str):
                out.append((e, seed))
            elif seed in {int(s) for s in e.seeds}:
                out.append((e.exp, seed))
    return out


def targets(m: DictConfig, cfg: DictConfig) -> list[str]:
    """The evaluation targets of one experiment: its own, limited to `eval_targets` of the matrix.

    A matrix may list the targets of several experiments, for example one per city.
    """
    wanted, own = m.get("eval_targets") or [], cfg.eval.targets
    return [t for t in wanted if t in own] if wanted else list(own)


def check_targets(m: DictConfig) -> None:
    """Raise when `eval_targets` names a target that no experiment has."""
    known = set()
    for exp in dict.fromkeys(e for e, _ in runs(m)):
        known |= set(load_config(exp).eval.targets)
    if unknown := [t for t in m.get("eval_targets") or [] if t not in known]:
        raise ValueError(f"eval_targets not in any experiment: {unknown}")


def _start_child() -> None:
    """Set up a process of `isolated` like a command, and end it when its parent ends."""
    from orx.cli import setup

    def end_with_parent() -> None:
        multiprocessing.parent_process().join()
        os._exit(1)

    setup()
    threading.Thread(target=end_with_parent, daemon=True).start()


def isolated(fn, *args, grace_s: float = 120.0) -> None:
    """Run `fn(*args)` in a new process and raise its exception here.

    A CUDA error can leave a process unable to use the GPU, and such a process can hang in the GPU
    driver when it exits. The caller waits up to `grace_s` seconds for the exit, because the memory
    cap of the next run depends on the free GPU memory (`orx.envinfo.limit_cuda_memory`). It then
    adds the process to `stuck` and continues without it. Python joins every child at its own exit,
    so a command with a living process in `stuck` must end with `os._exit`.
    """
    spawn = multiprocessing.get_context("spawn")
    pool = ProcessPoolExecutor(1, mp_context=spawn, initializer=_start_child)
    try:
        pool.submit(fn, *args).result()
    finally:
        children = multiprocessing.active_children()
        pool.shutdown(wait=False)
        for p in children:
            p.join(grace_s)
            if p.is_alive():
                log.error("process %d does not exit, the batch continues without it", p.pid)
                stuck.append(p)


def _fit(exp: str, seed: int) -> None:
    from orx.train import fit

    fit(load_config(exp), seed)


def run(name: str | Path, stages=STAGES, device: str | None = None) -> list[str]:
    """Train and evaluate the matrix. Returns the failed steps, empty if all succeeded."""
    from orx.evaluate import evaluate
    from orx.train import finished

    m = load_matrix(name)
    failed = []
    if "labels" in stages and m.get("labels"):
        from orx.data.label_errors import run as run_labels

        try:
            run_labels(m)
        except Exception:
            log.exception("labels failed")
            failed.append("labels")
    if "train" in stages:
        for exp, seed in runs(m):
            try:
                cfg = load_config(exp)
                if cfg.get("zeroshot"):  # E-B5 runs come from the zeroshot stage
                    continue
                if finished(cfg, seed):
                    log.info("skip: %s seed %d is complete", exp, seed)
                    continue
                isolated(_fit, exp, seed)
            except Exception:
                log.exception("train failed: %s seed %d", exp, seed)
                failed.append(f"train {exp} seed {seed}")
    if "eval" in stages:
        check_targets(m)
        for exp, seed in runs(m):
            cfg = load_config(exp)
            if cfg.get("zeroshot"):
                continue
            for target in targets(m, cfg):
                try:
                    evaluate(cfg, seed, target=target, device=device)
                except Exception:
                    log.exception("eval failed: %s seed %d target %s", exp, seed, target)
                    failed.append(f"eval {exp} seed {seed} {target}")
                finally:
                    free_cuda_memory()
    if "zeroshot" in stages and m.get("zeroshot"):
        from orx.zeroshot import run as run_zeroshot

        try:
            run_zeroshot(m, device=device)
        except Exception:
            log.exception("zeroshot failed")
            failed.append("zeroshot")
        finally:
            free_cuda_memory()
    if "threshold" in stages and m.get("threshold"):
        from orx.evaluate import tune_threshold

        check_targets(m)
        ckpt, tag = str(m.threshold.ckpt), str(m.threshold.tag)
        for exp, seed in runs(m):
            cfg = load_config(exp)
            try:
                cfg.eval.threshold = tune_threshold(cfg, seed, ckpt=ckpt, device=device)
                for target in targets(m, cfg):
                    evaluate(cfg, seed, target=target, ckpt=ckpt, device=device, tag=tag)
            except Exception:
                log.exception("threshold failed: %s seed %d", exp, seed)
                failed.append(f"threshold {exp} seed {seed}")
            finally:
                free_cuda_memory()
    if "m7" in stages:
        from orx.evaluate import tune_graph

        tag = str(m.get("m7_tag") or "m7")
        grid = OmegaConf.to_container(m.m7_grid) if m.get("m7_grid") else None
        for exp in m.get("m7") or []:
            cfg = load_config(exp)
            try:
                params = tune_graph(cfg, m.seeds, device=device, grid=grid, name=tag)
                cfg.eval.graph = {**(cfg.eval.graph or {}), "apls": True, "postprocess": params}
                for seed in m.seeds:
                    for target in cfg.eval.targets:
                        evaluate(cfg, int(seed), target=target, device=device, tag=tag)
            except Exception:
                log.exception("m7 failed: %s", exp)
                failed.append(f"m7 {exp}")
            finally:
                free_cuda_memory()
    if "missing" in stages and m.get("missing"):
        from orx.conflate import run_matrix

        failed += run_matrix(m)
    if "width" in stages and m.get("width"):
        from orx.width import run_matrix as run_width

        failed += run_width(m)
    if "offsets" in stages and m.get("offsets"):
        from orx.offsets import run as run_offsets

        try:
            run_offsets(m)
        except Exception:
            log.exception("offsets failed")
            failed.append("offsets")
    if "lanes" in stages and m.get("lanes"):
        from orx.lanes import run_matrix as run_lanes

        failed += run_lanes(m, device=device)
        free_cuda_memory()
    if "export" in stages and m.get("export"):
        from orx.export import run as run_export

        try:
            run_export(m, device=device)
        except Exception:
            log.exception("export failed")
            failed.append("export")
        finally:
            free_cuda_memory()
    if "carla" in stages and m.get("carla"):
        from orx.carla_check import run as run_carla

        try:
            if not run_carla(m)["passed"]:
                failed.append("carla")
        except Exception:
            log.exception("CARLA check failed")
            failed.append("carla")
    return failed
