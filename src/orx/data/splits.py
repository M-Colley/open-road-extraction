"""`orx split`: tile filter counts, spatial block splits, and leave-one-city-out (LOCO) splits.

Blocks are the zoom 15 tiles that contain the chip centroids. Within each AOI, blocks are ordered
by a seeded SHA-256 hash and assigned to train, val, and test by the cumulative chip count.
"""

from __future__ import annotations

import hashlib
import logging
import math
from pathlib import Path

import geopandas as gpd
import mercantile
import numpy as np
import pandas as pd
import shapely

from orx.config import load_data_config
from orx.data.osm import SNAPSHOTS, load_roads
from orx.data.tiles import chip_index
from orx.paths import data_dir, results_dir

log = logging.getLogger(__name__)
SPLITS = np.array(["train", "val", "test"])


def tile_way_counts(index: pd.DataFrame, roads: gpd.GeoDataFrame, zoom: int) -> pd.Series:
    """Number of distinct road ways that intersect the zoom `zoom` tile of each chip centroid."""
    tiles = index[["tile_x", "tile_y"]].drop_duplicates().reset_index(drop=True)
    boxes = [shapely.box(*mercantile.bounds(x, y, zoom)) for x, y in tiles.itertuples(index=False)]
    tiles = gpd.GeoDataFrame(tiles, geometry=boxes, crs="EPSG:4326")
    hits = gpd.sjoin(roads[["osmid", "geometry"]], tiles, predicate="intersects")
    per_tile = hits.groupby(["tile_x", "tile_y"])["osmid"].nunique()
    keys = pd.MultiIndex.from_frame(index[["tile_x", "tile_y"]])
    return pd.Series(per_tile.reindex(keys, fill_value=0).to_numpy(), index=index.index)


def block_splits(index: pd.DataFrame, seed: int, fractions) -> pd.Series:
    """train, val, or test per chip; whole blocks per AOI, ordered by a seeded hash."""
    edges = np.cumsum(fractions)[:-1]
    out = pd.Series("", index=index.index, dtype=object)
    for aoi, chips in index.groupby("aoi"):
        sizes = chips.groupby(["tile_x", "tile_y"]).size()
        digest = [
            hashlib.sha256(f"{seed}/{aoi}/{x}/{y}".encode()).hexdigest() for x, y in sizes.index
        ]
        order = np.argsort(digest)
        n = sizes.to_numpy()[order]
        middle = (np.cumsum(n) - n / 2) / n.sum()
        names = SPLITS[np.searchsorted(edges, middle, side="right")]
        split_of = dict(zip(sizes.index[order], names, strict=True))
        out[chips.index] = [
            split_of[(x, y)] for x, y in zip(chips.tile_x, chips.tile_y, strict=True)
        ]
    return out


def subset_train(
    rows: pd.DataFrame, fraction: float, unit: str = "blocks", seed: int = 0
) -> pd.Series:
    """True for the rows outside the train split and for the train rows of a block subsample.

    Within each AOI, the train blocks are ordered by a seeded hash. `unit: blocks` keeps the first
    ceil(fraction * blocks). `unit: chips` keeps the shortest prefix of blocks that holds at least
    fraction * chips, and at least one block. A smaller fraction gives a subset of a larger one.
    """
    if unit not in ("blocks", "chips"):
        raise ValueError(f"unknown subset unit {unit!r}")
    keep = pd.Series(True, index=rows.index)
    for aoi, chips in rows[rows["split"] == "train"].groupby("aoi"):
        sizes = chips.groupby(["tile_x", "tile_y"]).size()
        digest = [
            hashlib.sha256(f"{seed}/subset/{aoi}/{x}/{y}".encode()).hexdigest()
            for x, y in sizes.index
        ]
        order = np.argsort(digest)
        n = sizes.to_numpy()[order]
        if unit == "blocks":
            k = math.ceil(fraction * len(n))
        else:
            k = int(np.searchsorted(np.cumsum(n), fraction * n.sum(), side="left")) + 1
        chosen = set(sizes.index[order[: min(k, len(n))]])
        keep[chips.index] = [
            (x, y) in chosen for x, y in zip(chips.tile_x, chips.tile_y, strict=True)
        ]
    return keep


def scheme_split(chips: pd.DataFrame, scheme: str) -> pd.Series:
    """Split labels for `block` or `loco_<aoi>`.

    LOCO holds out every chip of one AOI as test. The other AOIs train on their train and test
    blocks and validate on their val blocks.
    """
    if scheme == "block":
        return chips["split"]
    if scheme.startswith("loco_"):
        held_out = scheme.removeprefix("loco_")
        if held_out not in set(chips["aoi"]):
            raise ValueError(f"unknown AOI in split scheme {scheme!r}")
        out = chips["split"].replace({"test": "train"})
        return out.where(chips["aoi"] != held_out, "test")
    raise ValueError(f"unknown split scheme {scheme!r}")


def filter_flags(chips: pd.DataFrame, cfg) -> pd.DataFrame:
    """Add `pass_tile_filter` (OSM ways in the chip's tile) and `pass_valid` (valid imagery).

    The tile filter applies to OSM-supervised training only. The valid-fraction filter applies to
    every split. A chip without a `valid_frac` value (not processed yet) fails it.
    """
    tf = cfg.tile_filter
    chips = chips.copy()
    chips["pass_tile_filter"] = chips[f"n_ways_{tf.snapshot}"] >= tf.min_ways
    valid = chips["valid_frac"] if "valid_frac" in chips else pd.Series(np.nan, chips.index)
    chips["pass_valid"] = valid >= cfg.min_valid_frac
    return chips


MANIFEST_COLUMNS = ["id", "image", "mask", "split", "aoi", "tile_x", "tile_y"]


def track_a_manifest(data, chips: pd.DataFrame | None = None) -> pd.DataFrame:
    """Train, val, and test rows of `data.aois` under `data.split.scheme`.

    Train rows take `data.label_train` and need valid imagery. Human training labels (`human_*`)
    need a human label, and with `data.tile_filter.human` also the tile filter (E-A7). Every other
    training label set needs the tile filter: the OSM sets and the M5 targets (`pseudo_*`), which
    exist for the training chips of their OSM teacher. Val and test rows take `data.label_eval`
    and need valid imagery and human labels.
    The flags are recomputed from `data`, so experiments can change the filter thresholds.
    `data.train_subset` ({fraction, unit, seed}) keeps a block subsample of the train rows
    (`subset_train`). `chips` defaults to `results/data/chips.csv`.
    """
    if chips is None:
        chips = pd.read_csv(results_dir() / "data" / "chips.csv")
    chips = filter_flags(chips[chips["aoi"].isin(list(data.aois))], data)
    split = scheme_split(chips, data.split.scheme)
    train = split == "train"
    if str(data.label_train).startswith("human_"):
        need = chips["has_human"]
        if data.tile_filter.get("human", False):
            need = need & chips["pass_tile_filter"]
    else:
        need = chips["pass_tile_filter"]
    keep = chips["pass_valid"] & np.where(train, need, chips["has_human"])
    label = np.where(train, data.label_train, data.label_eval)
    out = chips.assign(
        split=split,
        image="images/" + chips["id"] + ".tif",
        mask="labels/" + pd.Series(label, index=chips.index) + "/" + chips["id"] + ".tif",
    )[keep]
    sub = data.get("train_subset")
    if sub:
        out = out[subset_train(out, sub.fraction, sub.get("unit", "blocks"), sub.get("seed", 0))]
    return out[MANIFEST_COLUMNS].reset_index(drop=True)


def chip_counts(chips: pd.DataFrame) -> pd.DataFrame:
    """Chips per AOI and split: all, with human labels, and usable for training and evaluation."""
    flags = chips.assign(
        chips=1,
        train_ready=chips["pass_valid"] & chips["pass_tile_filter"],
        eval_ready=chips["pass_valid"] & chips["has_human"],
    )
    cols = ["chips", "has_human", "pass_valid", "pass_tile_filter", "train_ready", "eval_ready"]
    return flags.groupby(["aoi", "split"])[cols].sum().astype(int).reset_index()


def _outputs(out: Path, processed: bool) -> list[Path]:
    """The files of `run`: the chip table first, the counts, and with a label table also the QA
    mosaic and the noise tables."""
    names = ["chips.csv", "chip_counts.csv"]
    if processed:
        names += [
            "qa_mosaic.jpg",
            "noise_osm_vs_human.csv",
            "noise_per_chip.csv",
            "noise_by_class.csv",
        ]
    return [out / name for name in names]


def _cached(files: list[Path], processed: Path, aois: list[str]) -> pd.DataFrame | None:
    """The chip table of an earlier run, or `None` when an output is missing, the label table is
    newer than the chip table, or the chip table covers other AOIs."""
    if not all(f.is_file() for f in files):
        return None
    if processed.is_file() and processed.stat().st_mtime > files[0].stat().st_mtime:
        return None
    chips = pd.read_csv(files[0])
    return chips if set(chips["aoi"]) == set(aois) else None


def run(aois: list[str] | None = None, force: bool = False) -> pd.DataFrame:
    """Write `results/data/chips.csv`, the chip counts, the QA mosaic, and the OSM noise tables.

    The step returns the existing chip table when every output exists, the label table
    (`processed.parquet`) is not newer than the chip table, and the chip table covers the
    requested AOIs. `force` recomputes every output.
    """
    cfg = load_data_config("spacenet")
    keys = list(aois or cfg.aois)
    processed = data_dir() / cfg.root / "processed.parquet"
    out = results_dir() / "data"
    if not force:
        cached = _cached(_outputs(out, processed.is_file()), processed, keys)
        if cached is not None:
            log.info("the outputs in %s are current; --force recomputes them", out)
            return cached
    zoom = cfg.tile_filter.zoom
    frames = []
    for key in keys:
        index = chip_index(key, zoom=zoom)
        for snap in SNAPSHOTS:
            index[f"n_ways_{snap}"] = tile_way_counts(index, load_roads(key, snap, cfg), zoom)
        frames.append(index.drop(columns="geometry"))
    chips = pd.concat(frames, ignore_index=True)
    chips["has_human"] = chips["raw_label"].notna()
    chips["split"] = block_splits(chips, cfg.split.seed, list(cfg.split.fractions))
    if processed.is_file():
        done = pd.read_parquet(processed, columns=["id", "width", "height", "valid_frac"])
        chips = chips.merge(done, on="id", how="left")
    chips = filter_flags(chips, cfg)
    out.mkdir(parents=True, exist_ok=True)
    chips.to_csv(out / "chips.csv", index=False, lineterminator="\n")
    counts = chip_counts(chips)
    counts.to_csv(out / "chip_counts.csv", index=False, lineterminator="\n")
    log.info("chips per AOI and split:\n%s", counts.to_string(index=False))
    if processed.is_file():
        from orx.data.noise import noise_table
        from orx.viz import qa_mosaic

        shown = chips[chips["pass_valid"] & chips["has_human"]]
        qa_mosaic(shown, data_dir() / cfg.root, out / "qa_mosaic.jpg", seed=cfg.split.seed)
        table, per_chip, classes = noise_table(chips, cfg)
        table.to_csv(out / "noise_osm_vs_human.csv", index=False, lineterminator="\n")
        per_chip.to_csv(out / "noise_per_chip.csv", index=False, lineterminator="\n")
        classes.to_csv(out / "noise_by_class.csv", index=False, lineterminator="\n")
        log.info("noise table:\n%s", table.to_string(index=False))
    return chips
