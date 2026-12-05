import json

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
