"""Parallel downloads with retries, resume, and a SHA-256 manifest.

A file counts as present when it exists with the remote size and the manifest holds its hash.
Single-part S3 objects carry their MD5 as ETag, and every download checks it.
"""

from __future__ import annotations

import hashlib
import logging
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger(__name__)
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
MANIFEST_COLUMNS = ["path", "size", "etag", "sha256"]
CHUNK = 1 << 20


def http_session(workers: int = 16) -> requests.Session:
    retry = Retry(total=6, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504))
    sess = requests.Session()
    adapter = HTTPAdapter(max_retries=retry, pool_maxsize=workers)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers["User-Agent"] = "open-road-extraction"
    return sess


@dataclass(frozen=True)
class RemoteFile:
    url: str
    key: str
    size: int = -1  # -1: unknown
    etag: str = ""  # S3 single-part ETag (an MD5); empty: unchecked


def list_s3(bucket_url: str, prefix: str, sess: requests.Session) -> list[RemoteFile]:
    """List a public S3 bucket over HTTPS (ListObjectsV2) without credentials."""
    files, token = [], None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        r = sess.get(bucket_url, params=params, timeout=60)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for c in root.findall("s3:Contents", S3_NS):
            key = c.findtext("s3:Key", namespaces=S3_NS)
            files.append(
                RemoteFile(
                    url=f"{bucket_url.rstrip('/')}/{key}",
                    key=key,
                    size=int(c.findtext("s3:Size", namespaces=S3_NS)),
                    etag=c.findtext("s3:ETag", namespaces=S3_NS).strip('"'),
                )
            )
        if root.findtext("s3:IsTruncated", namespaces=S3_NS) != "true":
            return files
        token = root.findtext("s3:NextContinuationToken", namespaces=S3_NS)


def _md5_ok(md5: str, etag: str) -> bool:
    return not etag or "-" in etag or md5 == etag  # multipart ETags are not an MD5


def _size_ok(size: int, f: RemoteFile) -> bool:
    return f.size < 0 or size == f.size


def _hashes(path: Path) -> tuple[str, str]:
    sha, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def fetch(sess: requests.Session, f: RemoteFile, dest: Path) -> tuple[int, str]:
    """Download one file through a `.part` file. Returns its size and SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    sha, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    with sess.get(f.url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with tmp.open("wb") as out:
            for chunk in r.iter_content(CHUNK):
                out.write(chunk)
                sha.update(chunk)
                md5.update(chunk)
    size = tmp.stat().st_size
    if not _size_ok(size, f) or not _md5_ok(md5.hexdigest(), f.etag):
        tmp.unlink()
        raise OSError(f"size or MD5 mismatch: {f.url}")
    tmp.replace(dest)
    return size, sha.hexdigest()


def _write_manifest(rows: dict[str, dict], manifest: Path) -> None:
    manifest.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(rows.values()), columns=MANIFEST_COLUMNS).sort_values("path")
    df.to_csv(manifest, index=False, lineterminator="\n")


def mirror(
    files: list[RemoteFile],
    root: Path,
    relpath: Callable[[RemoteFile], str],
    manifest: Path,
    workers: int = 16,
    verify: bool = False,
    force: bool = False,
) -> pd.DataFrame:
    """Bring `root` in line with `files` and record SHA-256 hashes in `manifest`.

    `verify` rehashes files that look present. `force` downloads every file again. Manifest rows of
    files outside `files` stay as long as the file exists.
    """
    old = (
        pd.read_csv(manifest, dtype={"etag": str}, keep_default_na=False)
        if manifest.is_file()
        else None
    )
    old = old.set_index("path") if old is not None else pd.DataFrame(columns=MANIFEST_COLUMNS[1:])
    wanted = {relpath(f): f for f in files}
    rows = {
        rel: {"path": rel, **old.loc[rel].to_dict()}
        for rel in old.index.difference(list(wanted))
        if (root / rel).is_file()
    }
    todo: list[tuple[RemoteFile, str]] = []
    for rel, f in wanted.items():
        dest = root / rel
        if force or not dest.is_file() or not _size_ok(dest.stat().st_size, f):
            todo.append((f, rel))
            continue
        known = rel in old.index and old.at[rel, "etag"] == f.etag
        if known and not verify:
            rows[rel] = {"path": rel, **old.loc[rel].to_dict()}
            continue
        sha, md5 = _hashes(dest)
        if _md5_ok(md5, f.etag) and (not known or old.at[rel, "sha256"] == sha):
            rows[rel] = {"path": rel, "size": dest.stat().st_size, "etag": f.etag, "sha256": sha}
        else:
            todo.append((f, rel))

    log.info("%d files present, %d to download", len(wanted) - len(todo), len(todo))
    sess = http_session(workers)
    failures = []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fetch, sess, f, root / rel): (f, rel) for f, rel in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            f, rel = futures[fut]
            try:
                size, sha = fut.result()
                rows[rel] = {"path": rel, "size": size, "etag": f.etag, "sha256": sha}
            except (OSError, requests.RequestException) as e:
                failures.append(f"{rel}: {e}")
            if i % 250 == 0:
                _write_manifest(rows, manifest)
                log.info("downloaded %d of %d", i, len(todo))
    _write_manifest(rows, manifest)
    if failures:
        raise RuntimeError(
            f"{len(failures)} downloads failed; rerun to resume. First: {failures[0]}"
        )
    return pd.read_csv(manifest, dtype={"etag": str}, keep_default_na=False)
