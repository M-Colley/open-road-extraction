import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
from rasterio.transform import Affine
from shapely.geometry import LineString

from orx.vectorize import _layers, chip_graph, read_edges


def _write_mask(path, size=64, crs="EPSG:32611"):
    transform = Affine(0.6, 0, 500000.0, 0, -0.6, 4000000.0)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=1,
        dtype="uint8",
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(np.zeros((size, size), dtype="uint8"), 1)
    return path


def test_chip_graph_plus_shape(tmp_path):
    mask = _write_mask(tmp_path / "mask.tif")
    prob = np.zeros((64, 64), dtype=np.uint8)
    prob[31:34, :] = 255
    prob[:, 31:34] = 255
    out = chip_graph({"id": "c0", "prob": prob, "mask": mask, "threshold": 0.5, "ignore": 255})
    assert out["id"] == "c0"
    assert out["crs"] == "EPSG:32611"
    assert out["edges"]
    total = sum(e[3] for e in out["edges"])
    # Two arms of 64 px at 0.6 m give 76.8 m; skeleton ends shrink by a few pixels.
    assert 55 < total < 80
    for _, _, wkb, length in out["edges"]:
        geom = shapely.from_wkb(wkb)
        assert isinstance(geom, LineString)
        assert length > 0
    degrees = sorted(d for *_, d in out["nodes"])
    assert max(degrees) >= 3
    assert degrees.count(1) >= 4
    assert degrees.count(4) == 1 or degrees.count(3) >= 2


def test_chip_graph_ignore_pixels_removed(tmp_path):
    mask = _write_mask(tmp_path / "mask.tif")
    with rasterio.open(mask, "r+") as dst:
        arr = dst.read(1)
        arr[:, 40:] = 255
        dst.write(arr, 1)
    prob = np.zeros((64, 64), dtype=np.uint8)
    prob[31:34, :] = 255
    out = chip_graph({"id": "c0", "prob": prob, "mask": mask, "threshold": 0.5, "ignore": 255})
    total = sum(e[3] for e in out["edges"])
    assert 0 < total < 40 * 0.6 + 1


def _graph(chip, crs, x0):
    line = LineString([(x0, 0), (x0 + 10, 0)])
    line2 = LineString([(x0 + 10, 0), (x0 + 10, 5)])
    return {
        "id": chip,
        "crs": crs,
        "edges": [(0, 1, line.wkb, 10.0), (1, 2, line2.wkb, 5.0)],
        "nodes": [(0, x0, 0.0, 1), (1, x0 + 10, 0.0, 2), (2, x0 + 10, 5.0, 1)],
    }


def test_layers_gpkg_roundtrip(tmp_path):
    graphs = [
        _graph("c1", "EPSG:32611", 500000.0),
        _graph("c2", "EPSG:32611", 500100.0),
        _graph("c3", "EPSG:32610", 600000.0),
    ]
    aois = pd.Series({"c1": "a", "c2": "a", "c3": "b"})
    layers = _layers(graphs, aois)
    assert set(layers) == {"edges_a", "nodes_a", "edges_b", "nodes_b"}
    assert layers["edges_a"].crs.to_epsg() == 32611
    assert layers["edges_b"].crs.to_epsg() == 32610
    assert layers["nodes_b"].crs.to_epsg() == 32610
    assert len(layers["edges_a"]) == 4
    assert len(layers["nodes_a"]) == 6
    path = tmp_path / "graph.gpkg"
    for name, layer in layers.items():
        layer.to_file(path, layer=name, driver="GPKG")
    assert {n for n, _ in pyogrio.list_layers(path)} == set(layers)
    assert gpd.read_file(path, layer="edges_b").crs.to_epsg() == 32610
    assert gpd.read_file(path, layer="nodes_a")["degree"].tolist() == [1, 2, 1, 1, 2, 1]

    edges = read_edges(path).sort_values(["aoi", "chip"]).reset_index(drop=True)
    assert edges["aoi"].tolist() == ["a", "a", "a", "a", "b", "b"]
    assert edges["chip"].tolist() == ["c1", "c1", "c2", "c2", "c3", "c3"]
    expected = [shapely.from_wkb(e[2]) for g in graphs for e in g["edges"]]
    got = shapely.from_wkb(edges["wkb"].to_numpy())
    assert all(shapely.equals(a, b) for a, b in zip(expected, got, strict=True))
