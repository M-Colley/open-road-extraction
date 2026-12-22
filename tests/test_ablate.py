import atexit
import logging
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures.process import BrokenProcessPool
from operator import truediv

import psutil
import pytest
from omegaconf import OmegaConf

from orx import ablate


def write_matrix(path, **extra):
    m = {"experiments": ["a", "b"], "seeds": [0, 1], **extra}
    path.write_text(OmegaConf.to_yaml(OmegaConf.create(m)))
    return path


def test_load_matrix_by_path_default_name(tmp_path):
    m = ablate.load_matrix(write_matrix(tmp_path / "mymatrix.yaml"))
    assert m.name == "mymatrix"
    named = ablate.load_matrix(write_matrix(tmp_path / "x.yaml", name="given"))
    assert named.name == "given"


def test_load_matrix_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        ablate.load_matrix(tmp_path / "nope.yaml")


def test_runs_are_seed_major(tmp_path):
    m = ablate.load_matrix(write_matrix(tmp_path / "m.yaml"))
    assert ablate.runs(m) == [("a", 0), ("b", 0), ("a", 1), ("b", 1)]


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    import orx.evaluate
    import orx.train

    calls = {"fit": [], "eval": [], "free": 0}
    monkeypatch.setattr(
        ablate,
        "load_config",
        lambda exp: OmegaConf.create({"name": exp, "eval": {"targets": {"t1": {}, "t2": {}}}}),
    )
    monkeypatch.setattr(ablate, "free_cuda_memory", lambda: calls.update(free=calls["free"] + 1))

    def fit(cfg, seed, force=False):
        calls["fit"].append((cfg.name, seed))
        if (cfg.name, seed) == ("a", 0):
            raise RuntimeError("boom")

    def evaluate(cfg, seed, target=None, device=None, **kw):
        calls["eval"].append((cfg.name, seed, target, device))
        if (cfg.name, seed, target) == ("b", 1, "t2"):
            raise RuntimeError("boom")

    monkeypatch.setattr(orx.train, "fit", fit)
    monkeypatch.setattr(orx.train, "finished", lambda cfg, seed: False)
    # The fakes live in this process, so the training step must run here.
    monkeypatch.setattr(ablate, "isolated", lambda fn, *args: fn(*args))
    monkeypatch.setattr(orx.evaluate, "evaluate", evaluate)
    return write_matrix(tmp_path / "m.yaml"), calls


def test_run_records_failures_and_continues(fakes):
    path, calls = fakes
    failed = ablate.run(path, device="cpu")
    assert failed == ["train a seed 0", "eval b seed 1 t2"]
    assert calls["fit"] == [("a", 0), ("b", 0), ("a", 1), ("b", 1)]
    assert len(calls["eval"]) == 8
    assert calls["eval"][0] == ("a", 0, "t1", "cpu")
    assert calls["free"] == 8  # after every evaluation, failed ones included


def test_run_stage_selection(fakes):
    path, calls = fakes
    assert ablate.run(path, stages=("train",)) == ["train a seed 0"]
    assert calls["eval"] == []
    calls["fit"].clear()
    failed = ablate.run(path, stages=("eval",))
    assert calls["fit"] == []
    assert failed == ["eval b seed 1 t2"]


def test_e_a1_matrix_references_resolve():
    m = ablate.load_matrix("e_a1")
    r = m.report
    assert {e for g in r.groups.values() for e in g} <= set(m.experiments)
    for t in r.tests:
        assert {t.a, t.b} <= set(r.groups)
        assert set(t.targets) <= set(r.targets)


def test_runs_with_per_experiment_seeds(tmp_path):
    entries = ["a", {"exp": "b", "seeds": [1]}, {"exp": "c", "seeds": [0, 2]}]
    m = ablate.load_matrix(write_matrix(tmp_path / "m.yaml", experiments=entries, seeds=[0, 1]))
    assert ablate.runs(m) == [("a", 0), ("c", 0), ("a", 1), ("b", 1)]


def test_load_matrix_extends(tmp_path):
    write_matrix(tmp_path / "base.yaml", name="basename", report={"kind": "t1", "seed": 0})
    child = tmp_path / "child.yaml"
    child.write_text(
        OmegaConf.to_yaml(
            OmegaConf.create(
                {"extends": str(tmp_path / "base.yaml"), "seeds": [5], "report": {"seed": 7}}
            )
        )
    )
    m = ablate.load_matrix(child)
    assert "extends" not in m
    assert m.name == "child"
    assert list(m.experiments) == ["a", "b"]
    assert list(m.seeds) == [5]
    assert m.report.kind == "t1" and m.report.seed == 7


def test_run_eval_targets_override(fakes, tmp_path):
    _, calls = fakes
    path = write_matrix(tmp_path / "m2.yaml", eval_targets=["t2"])
    ablate.run(path, stages=("eval",))
    assert {c[2] for c in calls["eval"]} == {"t2"}
    assert len(calls["eval"]) == 4
    calls["eval"].clear()
    ablate.run(write_matrix(tmp_path / "m3.yaml"), stages=("eval",))
    assert {c[2] for c in calls["eval"]} == {"t1", "t2"}


def test_run_eval_targets_unknown_raises(fakes, tmp_path):
    _, calls = fakes
    with pytest.raises(ValueError, match="t9"):
        ablate.run(write_matrix(tmp_path / "m2.yaml", eval_targets=["t9"]), stages=("eval",))
    assert calls["eval"] == []


def test_run_eval_targets_per_experiment(fakes, tmp_path, monkeypatch):
    # Each experiment evaluates only the listed targets that it has, as for one target per city.
    _, calls = fakes
    own = {"a": {"ta": {}, "t1": {}}, "b": {"tb": {}, "t1": {}}}
    monkeypatch.setattr(
        ablate,
        "load_config",
        lambda exp: OmegaConf.create({"name": exp, "eval": {"targets": own[exp]}}),
    )
    ablate.run(write_matrix(tmp_path / "m2.yaml", eval_targets=["ta", "tb"]), stages=("eval",))
    assert sorted((c[0], c[1], c[2]) for c in calls["eval"]) == [
        ("a", 0, "ta"),
        ("a", 1, "ta"),
        ("b", 0, "tb"),
        ("b", 1, "tb"),
    ]


def test_run_train_skips_finished_runs(fakes, monkeypatch):
    import orx.train

    path, calls = fakes
    started = []
    monkeypatch.setattr(orx.train, "finished", lambda cfg, seed: (cfg.name, seed) != ("b", 1))
    monkeypatch.setattr(ablate, "isolated", lambda fn, *args: started.append(args))
    assert ablate.run(path, stages=("train",)) == []
    assert started == [("b", 1)]
    assert calls["fit"] == []


def test_run_train_other_config_is_a_failed_step(fakes, monkeypatch):
    import orx.train

    path, calls = fakes

    def finished(cfg, seed):
        if (cfg.name, seed) == ("b", 0):
            raise RuntimeError("different config")
        return False

    monkeypatch.setattr(orx.train, "finished", finished)
    assert ablate.run(path, stages=("train",)) == ["train a seed 0", "train b seed 0"]
    assert calls["fit"] == [("a", 0), ("a", 1), ("b", 1)]


def test_isolated_raises_the_child_exception():
    with pytest.raises(ZeroDivisionError):
        ablate.isolated(truediv, 1, 0)


def test_isolated_child_that_dies():
    with pytest.raises(BrokenProcessPool):
        ablate.isolated(os._exit, 3)


def test_isolated_runs_in_another_process(tmp_path):
    out = tmp_path / "pid"
    code = f"import os, pathlib; pathlib.Path({str(out)!r}).write_text(str(os.getpid()))"
    ablate.isolated(exec, code)
    assert int(out.read_text()) != os.getpid()


def test_isolated_does_not_wait_for_a_hanging_exit(caplog, monkeypatch):
    monkeypatch.setattr(ablate, "stuck", [])  # restored after the test
    before = set(multiprocessing.active_children())
    try:
        with caplog.at_level(logging.ERROR, logger="orx.ablate"):
            ablate.isolated(atexit.register, time.sleep, 60, grace_s=0.5)
        hanging = set(multiprocessing.active_children()) - before
        assert len(hanging) == 1
        assert "does not exit" in caplog.text
        assert {p.pid for p in ablate.stuck} == {p.pid for p in hanging}
    finally:
        for p in set(multiprocessing.active_children()) - before:
            p.kill()
            p.join(10)


def _wait_for(condition, timeout_s: float) -> bool:
    end = time.monotonic() + timeout_s
    while not (ok := condition()) and time.monotonic() < end:
        time.sleep(0.1)
    return ok


def _gone(p: psutil.Process) -> bool:
    try:
        return not p.is_running() or p.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def test_isolated_child_ends_with_its_parent(tmp_path):
    marker = tmp_path / "pids"
    # The worker writes its pid and that of its parent once it runs the function.
    child = (
        "import os, pathlib, time; "
        f"p = pathlib.Path({str(marker)!r}); t = p.with_suffix('.tmp'); "
        "t.write_text(f'{os.getpid()} {os.getppid()}'); t.replace(p); time.sleep(120)"
    )
    code = f"from orx.ablate import isolated; isolated(exec, {child!r})"
    parent = subprocess.Popen([sys.executable, "-c", code])
    procs = []
    try:
        # On a loaded machine, the two processes can need minutes to import torch.
        _wait_for(lambda: marker.is_file() or parent.poll() is not None, 300)
        assert marker.is_file(), f"the worker did not start, exit code {parent.poll()}"
        worker, owner = (psutil.Process(int(x)) for x in marker.read_text().split())
        procs = [worker, owner]
        owner.kill()
        assert _wait_for(lambda: _gone(worker), 60), "the worker outlived its parent"
    finally:
        for p in procs:
            if not _gone(p):
                p.kill()
        parent.kill()
        parent.wait(10)
