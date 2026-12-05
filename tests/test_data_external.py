import sys
import types

import numpy as np
import pandas as pd
import pytest

from orx.data import deepglobe, massachusetts

HTML = """
<html><body>
<a href="http://example.org/d/test/sat/b_15.tiff">b</a>
<a href="a_15.tiff">a</a>
<a href="../index.html">up</a>
<a href="a_15.tiff">dup</a>
<a href="notes.txt">notes</a>
</body></html>
"""


def test_parse_hrefs():
    urls = massachusetts.parse_hrefs(HTML, "http://example.org/d/test/sat/")
    assert urls == [
        "http://example.org/d/test/sat/a_15.tiff",
        "http://example.org/d/test/sat/b_15.tiff",
    ]


def test_resampled_size():
    assert massachusetts.resampled_size(1500) == 2500
    assert massachusetts.resampled_size(1024, 0.5, 0.6) == 853


def test_resample_pair_size_and_values():
    img = np.random.default_rng(0).integers(0, 255, (60, 60, 3), dtype=np.uint8)
    mask = np.zeros((60, 60), np.uint8)
    mask[:30] = 1
    mask[:, :6] = 255
    img_r, mask_r = massachusetts.resample_pair(img, mask)
    assert img_r.shape == (100, 100, 3)
    assert mask_r.shape == (100, 100)
    assert set(np.unique(mask_r)) <= {0, 1, 255}


def test_mask_mapping():
    raw = np.array([[0, 127], [128, 255]], np.uint8)
    out = massachusetts.map_mask(raw, np.array([[False, False], [False, True]]))
    assert out.tolist() == [[0, 0], [1, 255]]
    assert deepglobe.binarize(np.array([[0, 127], [128, 255]], np.uint8)).tolist() == [
        [0, 0],
        [1, 1],
    ]


def test_white_nodata_rule():
    img = np.full((200, 200, 3), 100, np.uint8)
    img[:120, :100] = 255  # 12,000 px: ignored
    img[150:160, 150:160] = 255  # 100 px: kept
    img[190, :, :] = [255, 255, 254]  # not pure white
    ign = massachusetts.white_ignore(img)
    assert ign[:120, :100].all()
    assert ign.sum() == 12_000
    assert not massachusetts.white_ignore(np.full((50, 50, 3), 255, np.uint8)).any()


def test_prepare_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path))
    raw = tmp_path / "raw" / "massachusetts" / "test"
    img = np.full((200, 200, 3), 80, np.uint8)
    img[:120, :120] = 255
    raw_map = np.zeros((200, 200, 1), np.uint8)
    raw_map[:, 150:] = 255
    massachusetts.write_tif(raw / "sat" / "x_15.tiff", img)
    massachusetts.write_tif(raw / "map" / "x_15.tif", raw_map)
    table = massachusetts.prepare()
    assert table.loc[0, "split"] == "test"
    assert table.loc[0, "ignored_frac"] == pytest.approx((120 / 200) ** 2, abs=0.02)
    assert massachusetts.read_tif(tmp_path / "massachusetts" / "images" / "x_15.tif").shape == (
        333,
        333,
        3,
    )
    assert (tmp_path / "massachusetts" / "manifest.csv").is_file()
    again = massachusetts.prepare()
    assert again.equals(table)


def test_deepglobe_requires_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    for var in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "KAGGLE_CONFIG_DIR"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError, match=r"kaggle\.json"):
        deepglobe.download()


def test_deepglobe_replaces_partial_download(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    calls = []
    fake = types.SimpleNamespace(dataset_download=lambda handle, **kw: calls.append(kw))
    monkeypatch.setitem(sys.modules, "kagglehub", fake)
    monkeypatch.setattr(deepglobe, "has_credentials", lambda: True)
    monkeypatch.setattr(deepglobe, "_write_hashes", lambda *args: None)
    monkeypatch.setattr(deepglobe, "prepare", lambda force=False: None)
    deepglobe.download()
    (deepglobe.raw_dir() / "2.archive").write_bytes(b"partial")
    deepglobe.download()
    assert [c["force_download"] for c in calls] == [False, True]


def test_deepglobe_hashes_skip_markers_and_partials(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ORX_ROOT", str(tmp_path / "repo"))
    root = deepglobe.raw_dir()
    for rel in ("train/1_sat.jpg", ".complete/x/bundle.complete", "train/2_sat.jpg.part"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"x")
    table = deepglobe._write_hashes(2, verify=False, force=False)
    assert table["path"].tolist() == ["train/1_sat.jpg"]


def test_assign_splits_fractions_and_values():
    ids = pd.Series([f"{i:05d}" for i in range(2000)])
    out = deepglobe.assign_splits(ids)
    assert len(out) == len(ids)
    assert set(out) <= {"train", "val", "test"}
    for name, frac in zip(("train", "val", "test"), deepglobe.SPLIT_FRACTIONS, strict=True):
        assert (out == name).mean() == pytest.approx(frac, abs=0.02)


def test_assign_splits_deterministic_and_order_independent():
    ids = pd.Series([f"{i:05d}" for i in range(500)])
    a = deepglobe.assign_splits(ids)
    assert a.equals(deepglobe.assign_splits(ids))
    shuffled = ids.sample(frac=1.0, random_state=3).reset_index(drop=True)
    b = deepglobe.assign_splits(shuffled)
    assert dict(zip(ids, a, strict=True)) == dict(zip(shuffled, b, strict=True))
