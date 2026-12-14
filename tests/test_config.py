import pytest

from orx.config import (
    config_hash,
    data_root,
    load_config,
    load_exp,
    load_model_config,
)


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


def test_extends_overrides_and_keeps(tmp_path):
    (tmp_path / "base.yaml").write_text("a: 1\nb: {x: 1, y: 2}\nc: [1, 2]\n")
    (tmp_path / "child.yaml").write_text("extends: base\nb: {y: 3}\nd: 4\n")
    cfg = load_exp(tmp_path / "child.yaml")
    assert "extends" not in cfg
    assert cfg.a == 1
    assert cfg.b.x == 1
    assert cfg.b.y == 3
    assert cfg.d == 4
    assert list(cfg.c) == [1, 2]


def test_extends_chain(tmp_path):
    (tmp_path / "a.yaml").write_text("k: 1\nm: 1\n")
    (tmp_path / "b.yaml").write_text("extends: a\nk: 2\n")
    (tmp_path / "c.yaml").write_text("extends: b\nn: 3\n")
    cfg = load_exp(tmp_path / "c.yaml")
    assert (cfg.k, cfg.m, cfg.n) == (2, 1, 3)


def test_extends_circular(tmp_path):
    (tmp_path / "a.yaml").write_text("extends: b\n")
    (tmp_path / "b.yaml").write_text("extends: a\n")
    with pytest.raises(ValueError, match="circular"):
        load_exp(tmp_path / "a.yaml")


def test_e_a1_osm_vegas():
    cfg = load_config("e_a1_osm_vegas")
    assert cfg.data.split.scheme == "loco_vegas"
    assert cfg.data.root == "track_a"
    assert cfg.model.arch == "dlinknet"
    assert set(cfg.eval.targets) == {"vegas", "vegas_w12", "massachusetts", "deepglobe"}
    assert "data.label_eval=human_w12" in cfg.eval.targets.vegas_w12.overrides
    assert cfg.name == "e_a1_osm_vegas"


def test_e_a1_deepglobe():
    cfg = load_config("e_a1_deepglobe")
    assert cfg.data.root == "deepglobe"
    cities = {"vegas", "paris", "shanghai", "khartoum"}
    expected = cities | {f"{c}_w12" for c in cities} | {"massachusetts", "deepglobe"}
    assert set(cfg.eval.targets) == expected
    assert cfg.eval.targets.paris.data == "spacenet"


def test_e_a1_base_keys_reach_children():
    for name in ("e_a1_osm_vegas", "e_a1_deepglobe"):
        cfg = load_config(name)
        assert cfg.eval.targets.massachusetts.data == "massachusetts"
        assert cfg.eval.targets.massachusetts.batch_size == 1
        assert cfg.eval.targets.deepglobe.split == "test"


def test_config_hash_ignores_eval_targets_and_progress_bar():
    a = load_config("smoke")
    b = load_config("smoke")
    b.eval.targets = {"x": {"data": "smoke", "split": "test"}}
    b.train.progress_bar = not bool(a.train.progress_bar)
    assert config_hash(a) == config_hash(b)


def test_extends_list_later_wins(tmp_path):
    (tmp_path / "a.yaml").write_text("k: 1\nm: 1\nb: {x: 1, y: 1}\n")
    (tmp_path / "b.yaml").write_text("k: 2\nn: 2\nb: {y: 2}\n")
    (tmp_path / "c.yaml").write_text("extends: [a, b]\nb: {z: 3}\np: 3\n")
    cfg = load_exp(tmp_path / "c.yaml")
    assert (cfg.k, cfg.m, cfg.n, cfg.p) == (2, 1, 2, 3)
    assert (cfg.b.x, cfg.b.y, cfg.b.z) == (1, 2, 3)
    (tmp_path / "d.yaml").write_text("extends: [b, a]\n")
    assert load_exp(tmp_path / "d.yaml").k == 1


def test_extends_list_cycle_raises(tmp_path):
    (tmp_path / "a.yaml").write_text("extends: [b]\n")
    (tmp_path / "b.yaml").write_text("extends: [a]\n")
    with pytest.raises(ValueError, match="circular"):
        load_exp(tmp_path / "a.yaml")
