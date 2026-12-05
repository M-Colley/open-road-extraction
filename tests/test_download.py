import hashlib
from pathlib import Path

import pandas as pd
import pytest

from orx.data import download
from orx.data.download import RemoteFile, _md5_ok, _size_ok, list_s3, mirror
from orx.data.spacenet import AOIS, relpath


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ORX_ROOT", str(tmp_path / "repo"))


def test_md5_ok():
    assert _md5_ok("abc", "abc")
    assert not _md5_ok("abc", "def")
    assert _md5_ok("abc", "0123-5")  # multipart ETag
    assert _md5_ok("abc", "")  # unchecked


def test_size_ok_unknown():
    assert _size_ok(123, RemoteFile("u", "k"))
    assert _size_ok(5, RemoteFile("u", "k", size=5))
    assert not _size_ok(4, RemoteFile("u", "k", size=5))


def test_spacenet_relpath_and_aois():
    f = RemoteFile("u", "spacenet/SN3_roads/train/AOI_2_Vegas/PS-RGB/x.tif")
    assert relpath(f) == "SN3_roads/AOI_2_Vegas/PS-RGB/x.tif"
    assert len(AOIS) == 6
    for a in AOIS.values():
        assert pd.Timestamp(a.date).strftime("%Y-%m-%d") == a.date


CONTENT = {"a/1.bin": b"alpha", "a/2.bin": b"bravo!", "b/3.bin": b"charlie"}


def make_fetch(calls, fail=()):
    def fake(sess, f, dest: Path):
        calls.append(f.key)
        if f.key in fail:
            raise OSError("boom")
        data = CONTENT[f.key]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return len(data), hashlib.sha256(data).hexdigest()

    return fake


def files(keys=None):
    return [RemoteFile(f"http://x/{k}", k, size=len(CONTENT[k])) for k in keys or CONTENT]


def test_mirror_lifecycle(tmp_path, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(download, "fetch", make_fetch(calls))
    root, manifest = tmp_path / "root", tmp_path / "m" / "manifest.csv"
    run = lambda fs, **kw: mirror(fs, root, lambda f: f.key, manifest, workers=2, **kw)  # noqa: E731

    df = run(files())
    assert sorted(calls) == sorted(CONTENT)
    assert list(df.columns) == ["path", "size", "etag", "sha256"]
    got = dict(zip(df["path"], df["sha256"], strict=True))
    for k, v in CONTENT.items():
        assert got[k] == hashlib.sha256(v).hexdigest()

    calls.clear()
    run(files())
    assert calls == []

    # verify rehashes and keeps files that match
    hashed = []
    real = download._hashes
    monkeypatch.setattr(download, "_hashes", lambda p: (hashed.append(p), real(p))[1])
    run(files(), verify=True)
    assert len(hashed) == 3
    assert calls == []

    run(files(), force=True)
    assert sorted(calls) == sorted(CONTENT)

    # rows outside the current list survive while the file exists
    calls.clear()
    df = run(files(["a/1.bin"]))
    assert set(df["path"]) == set(CONTENT)
    (root / "b/3.bin").unlink()
    df = run(files(["a/1.bin"]))
    assert set(df["path"]) == {"a/1.bin", "a/2.bin"}
    assert calls == []


def test_mirror_failure_writes_manifest(tmp_path, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(download, "fetch", make_fetch(calls, fail={"a/2.bin"}))
    manifest = tmp_path / "manifest.csv"
    with pytest.raises(RuntimeError, match="1 downloads failed"):
        mirror(files(), tmp_path / "root", lambda f: f.key, manifest, workers=1)
    assert set(pd.read_csv(manifest)["path"]) == {"a/1.bin", "b/3.bin"}


class FakeResponse:
    def __init__(self, content: bytes):
        self.content = content

    def raise_for_status(self):
        pass


class FakeSession:
    def __init__(self, pages):
        self.pages, self.params = pages, []

    def get(self, url, params, timeout):
        self.params.append(dict(params))
        return FakeResponse(self.pages[len(self.params) - 1].encode())


def page(items, truncated, token=None):
    ns = "http://s3.amazonaws.com/doc/2006-03-01/"
    body = "".join(
        f'<Contents><Key>{k}</Key><Size>{s}</Size><ETag>"{e}"</ETag></Contents>'
        for k, s, e in items
    )
    extra = f"<NextContinuationToken>{token}</NextContinuationToken>" if token else ""
    return (
        f'<ListBucketResult xmlns="{ns}">{body}<IsTruncated>{str(truncated).lower()}</IsTruncated>'
        f"{extra}</ListBucketResult>"
    )


def test_list_s3_pagination():
    sess = FakeSession(
        [
            page([("p/a.tif", 10, "aa"), ("p/b.tif", 20, "bb-3")], True, "tok1"),
            page([("p/c.tif", 30, "cc")], False),
        ]
    )
    out = list_s3("https://bucket.s3.amazonaws.com/", "p/", sess)
    assert [f.key for f in out] == ["p/a.tif", "p/b.tif", "p/c.tif"]
    assert [f.size for f in out] == [10, 20, 30]
    assert [f.etag for f in out] == ["aa", "bb-3", "cc"]
    assert out[0].url == "https://bucket.s3.amazonaws.com/p/a.tif"
    assert "continuation-token" not in sess.params[0]
    assert sess.params[1]["continuation-token"] == "tok1"
    assert sess.params[1]["prefix"] == "p/"
