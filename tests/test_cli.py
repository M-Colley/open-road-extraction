import json
import os
import subprocess
import sys

import pandas as pd
import pytest
from omegaconf import OmegaConf

from orx.cli import build_parser, main


def test_parse_env():
    a = build_parser().parse_args(["env"])
    assert a.command == "env"
    assert a.benchmark is False


def test_parse_train():
    a = build_parser().parse_args(["train", "--exp", "smoke", "--seed", "1", "train.max_steps=20"])
    assert (a.command, a.exp, a.seed) == ("train", "smoke", 1)
    assert a.overrides == ["train.max_steps=20"]
    assert a.force is False


def test_parse_eval():
    a = build_parser().parse_args(["eval", "--exp", "smoke", "--split", "test"])
    assert (a.command, a.split, a.ckpt) == ("eval", "test", "best")


def test_parse_smoke():
    a = build_parser().parse_args(["smoke", "--steps", "40"])
    assert (a.command, a.steps, a.device) == ("smoke", 40, "cpu")


def test_main_env_returns_zero(capsys):
    assert main(["env"]) == 0
    assert isinstance(json.loads(capsys.readouterr().out), dict)


def test_parse_eval_target_all():
    a = build_parser().parse_args(["eval", "--exp", "smoke", "--target", "all"])
    assert a.target == ["all"]


def test_parse_eval_target_list():
    a = build_parser().parse_args(["eval", "--exp", "smoke", "--target", "a", "b"])
    assert a.target == ["a", "b"]
    assert build_parser().parse_args(["eval", "--exp", "smoke"]).target is None


def test_parse_ablate():
    a = build_parser().parse_args(["ablate", "--matrix", "e_a1", "--stage", "train"])
    assert (a.command, a.matrix, a.stage, a.device) == ("ablate", "e_a1", "train", None)
    assert build_parser().parse_args(["ablate", "--matrix", "e_a1"]).stage == "all"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["ablate", "--matrix", "e_a1", "--stage", "bogus"])


def test_ablate_accepts_every_stage_of_the_runner():
    from orx.ablate import STAGES

    commands = next(a for a in build_parser()._actions if a.dest == "command").choices
    stage = next(a for a in commands["ablate"]._actions if a.dest == "stage")
    assert stage.choices == [*STAGES, "all"]


def test_workers_get_one_blas_thread():
    env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_NUM_THREADS"}
    code = "import os, orx; print(os.environ['OPENBLAS_NUM_THREADS'])"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert out.stdout.strip() == "1", out.stderr


def test_parse_report():
    a = build_parser().parse_args(["report", "--matrix", "e_a1", "--no-collect"])
    assert (a.command, a.matrix, a.no_collect) == ("report", "e_a1", True)
    assert build_parser().parse_args(["report", "--matrix", "e_a1"]).no_collect is False


def test_main_eval_targets_dispatch(monkeypatch, capsys):
    import orx.config
    import orx.evaluate

    cfg = OmegaConf.create({"name": "x", "eval": {"targets": {"t1": {}, "t2": {}}}})
    monkeypatch.setattr(orx.config, "load_config", lambda exp, overrides=None: cfg)
    calls = []

    def fake(cfg, seed, split, ckpt, force, device, target):
        calls.append((split, ckpt, target))
        return {"target": target}

    monkeypatch.setattr(orx.evaluate, "evaluate", fake)
    assert main(["eval", "--exp", "x", "--target", "all"]) == 0
    assert main(["eval", "--exp", "x", "--target", "t2"]) == 0
    assert main(["eval", "--exp", "x", "--split", "test"]) == 0
    assert calls == [
        ("val", "best", "t1"),
        ("val", "best", "t2"),
        ("val", "best", "t2"),
        ("test", "best", None),
    ]


def test_main_ablate_exit_code(monkeypatch, capsys):
    import orx.ablate

    seen = {}

    def fake(matrix, stages, device):
        seen.update(matrix=matrix, stages=stages)
        return ["train a seed 0"]

    monkeypatch.setattr(orx.ablate, "run", fake)
    assert main(["ablate", "--matrix", "m", "--stage", "eval"]) == 1
    assert seen == {"matrix": "m", "stages": ("eval",)}
    assert "failed: train a seed 0" in capsys.readouterr().out
    monkeypatch.setattr(orx.ablate, "run", lambda matrix, stages, device: [])
    assert main(["ablate", "--matrix", "m"]) == 0


def test_main_report_copy_flag(monkeypatch, capsys):
    import orx.report

    flags = []

    def fake(matrix, copy):
        flags.append(copy)
        return pd.DataFrame({"a": [1]}), pd.DataFrame()

    monkeypatch.setattr(orx.report, "run", fake)
    assert main(["report", "--matrix", "m"]) == 0
    assert main(["report", "--matrix", "m", "--no-collect"]) == 0
    assert flags == [True, False]


def test_git_state_lists_changed_code(monkeypatch):
    import subprocess

    from orx import envinfo

    status = " M src/orx/train.py\n?? docs/new.md\n M configs/defaults.yaml\n"

    def fake_run(cmd, **kw):
        out = status if "status" in cmd else "abc123\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(envinfo.subprocess, "run", fake_run)
    state = envinfo.git_state()
    assert state["git_commit"] == "abc123"
    assert state["git_dirty"] is True
    assert state["git_dirty_code"] == ["src/orx/train.py", "configs/defaults.yaml"]


ALLOC_KEYS = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")


@pytest.fixture
def no_alloc_conf(monkeypatch):
    """Remove both allocator settings and restore them after the test."""
    for k in ALLOC_KEYS:
        monkeypatch.setenv(k, "")  # records the original value for the teardown
        monkeypatch.delenv(k)
    return monkeypatch


def test_expandable_segments_set_when_absent(no_alloc_conf):
    from orx.cli import use_expandable_segments

    use_expandable_segments()
    assert os.environ["PYTORCH_ALLOC_CONF"] == "expandable_segments:True"


@pytest.mark.parametrize("key", ALLOC_KEYS)
def test_expandable_segments_keeps_user_setting(no_alloc_conf, key):
    from orx.cli import use_expandable_segments

    no_alloc_conf.setenv(key, "max_split_size_mb:128")
    use_expandable_segments()
    assert os.environ[key] == "max_split_size_mb:128"
    assert not (set(ALLOC_KEYS) - {key}) & set(os.environ)


def test_free_cuda_memory_logs_a_dead_gpu(monkeypatch, caplog):
    import torch

    from orx import envinfo

    def empty_cache():
        raise RuntimeError("CUDA error: unspecified launch failure")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    with caplog.at_level("ERROR", logger="orx.envinfo"):
        envinfo.free_cuda_memory()
    assert "unspecified launch failure" in caplog.text


@pytest.mark.parametrize("failed", [[], ["train a seed 0"]])
def test_cmd_ablate_stuck_processes(monkeypatch, failed):
    from argparse import Namespace

    from orx import ablate, cli

    class Exited(Exception):
        pass

    def exit_now(code):
        raise Exited(code)

    def process(alive: bool):
        return Namespace(is_alive=lambda: alive)

    monkeypatch.setattr(ablate, "run", lambda *a, **k: failed)
    monkeypatch.setattr(cli.os, "_exit", exit_now)
    args = Namespace(matrix="m", stage="train", device=None)
    code = int(bool(failed))
    for stuck in ([], [process(False)]):
        monkeypatch.setattr(ablate, "stuck", stuck)
        assert cli.cmd_ablate(args) == code
    monkeypatch.setattr(ablate, "stuck", [process(False), process(True)])
    with pytest.raises(Exited) as e:
        cli.cmd_ablate(args)
    assert e.value.args == (code,)
