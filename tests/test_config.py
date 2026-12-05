import pytest

from orx.config import config_hash, data_root, load_config, load_model_config


def test_merge_order():
    cfg = load_config("smoke")
    assert cfg.data.crop == 128
    assert cfg.model.weights is None
    assert cfg.optim.lr == 1e-3
    assert cfg.model.arch == "dlinknet"
    assert cfg.eval.threshold == 0.5
    assert cfg.name == "smoke"


def test_dotlist_overrides():
    cfg = load_config("smoke", ["optim.lr=0.01", "train.max_steps=30", "data.crop=64"])
    assert cfg.optim.lr == 0.01
    assert cfg.train.max_steps == 30
    assert cfg.data.crop == 64


def test_validate_rejects_non_multiple():
    with pytest.raises(ValueError, match="multiple"):
        load_config("smoke", ["train.max_steps=25"])


def test_config_hash_ignores_max_steps():
    a = load_config("smoke", ["train.max_steps=20"])
    b = load_config("smoke", ["train.max_steps=40"])
    assert config_hash(a) == config_hash(b)


def test_config_hash_changes_with_lr():
    a = load_config("smoke")
    b = load_config("smoke", ["optim.lr=0.5"])
    assert config_hash(a) != config_hash(b)


def test_load_model_config():
    cfg = load_model_config("dlinknet34")
    assert cfg.classes == 1
    assert cfg.encoder == "resnet34"


def test_data_root_relative_and_absolute(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path))
    cfg = load_config("smoke", [f"data.root={(tmp_path / 'abs').as_posix()}"])
    assert data_root(cfg) == (tmp_path / "abs").resolve()
    cfg = load_config("smoke", ["data.root=rel"])
    assert data_root(cfg) == (tmp_path / "rel").resolve()
