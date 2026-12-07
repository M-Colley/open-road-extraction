"""Track B download tests without network access."""

from __future__ import annotations

from io import BytesIO

import pytest
from omegaconf import OmegaConf
from PIL import Image

from orx.data import nl

BM = 153.6


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("ORX_DATA_DIR", str(tmp_path))
    return nl.load_cfg()


class Resp:
    def __init__(self, body=None, content=b"", ctype="application/json", status=200):
        self._body, self.content, self.status_code = body, content, status
        self.headers = {"Content-Type": ctype}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code != 200:
            raise OSError(self.status_code)


def test_region_blocks(cfg):
    for region, spec in cfg.regions.items():
        b = nl.region_blocks(cfg, region)
        n = cfg.region_blocks
        assert len(b) == n * n
        assert b.block.is_unique
        assert ((b.x1 - b.x0 - BM).abs() < 1e-6).all()
        assert ((b.y1 - b.y0 - BM).abs() < 1e-6).all()
        assert ((b.x0 / BM - (b.x0 / BM).round()).abs() * BM < 1e-6).all()
        xmin, ymin, xmax, ymax = nl.region_bounds(cfg, region)
        cx, cy = spec.center
        assert xmin <= cx <= xmax and ymin <= cy <= ymax
        assert xmax - xmin == pytest.approx(n * BM)
    assert len(nl.all_blocks(cfg)) == 3 * cfg.region_blocks**2
    assert nl.block_m(cfg) == pytest.approx(BM)


def test_fetch_image_request(cfg):
    buf = BytesIO()
    Image.new("RGB", (cfg.block_px, cfg.block_px), (10, 20, 30)).save(buf, "JPEG")
    calls = []

    class Sess:
        def get(self, url, params=None, timeout=None):
            calls.append((url, params))
            return Resp(content=buf.getvalue(), ctype="image/jpeg")

    row = nl.region_blocks(cfg, "zoetermeer").iloc[0]
    assert nl.fetch_image(Sess(), cfg, row) == buf.getvalue()
    url, p = calls[0]
    assert url == cfg.imagery.wms
    assert p["REQUEST"] == "GetMap" and p["VERSION"] == "1.3.0" and p["CRS"] == "EPSG:28992"
    assert p["BBOX"] == f"{row.x0},{row.y0},{row.x1},{row.y1}"
    assert p["WIDTH"] == p["HEIGHT"] == cfg.block_px
    assert p["FORMAT"] == "image/jpeg" and p["STYLES"] == "" and p["LAYERS"] == cfg.imagery.layer

    class Bad:
        def get(self, url, params=None, timeout=None):
            return Resp(content=b"<xml/>", ctype="text/xml")

    with pytest.raises(OSError):
        nl.fetch_image(Bad(), cfg, row)
    assert nl._world_file(cfg, row).splitlines()[:4] == ["0.08", "0", "0", "-0.08"]


def _feat(fid, level=0):
    return {
        "type": "Feature",
        "id": fid,
        "geometry": {"type": "Point", "coordinates": [1.0, 2.0]},
        "properties": {"functie": "rijbaan", "relatieve_hoogteligging": level},
    }


def test_fetch_bgt_paging_and_dedup(cfg):
    calls = []

    class Sess:
        def get(self, url, params=None, timeout=None):
            calls.append((url, params))
            if params is None:  # the next page
                return Resp({"features": [_feat("b", 1)], "links": []})
            if len(calls) == 1:
                links = [{"rel": "next", "href": url + "?cursor=2"}]
                return Resp({"features": [_feat("a")], "links": links})
            return Resp({"features": [_feat("a")], "links": []})  # duplicate across cells

    bounds = (0.0, 0.0, 2 * nl.CELL_M, nl.CELL_M)  # two cells
    gdf = nl.fetch_bgt(Sess(), cfg, "wegdeel", bounds)
    assert sorted(gdf["id"]) == ["a", "b"]
    assert gdf.crs.to_epsg() == 28992
    assert gdf["relatieve_hoogteligging"].dtype.kind == "i"
    first = calls[0][1]
    assert first["bbox-crs"] == first["crs"] == nl.CRS_URI
    assert first["datetime"] == cfg.bgt.datetime and first["f"] == "json"
    assert first["bbox"] == f"0,0,{nl.CELL_M:g},{nl.CELL_M:g}"


def test_fetch_bgt_empty_writes_valid_parquet(cfg, tmp_path):
    class Sess:
        def get(self, url, params=None, timeout=None):
            return Resp({"features": [], "links": []})

    gdf = nl.fetch_bgt(Sess(), cfg, "wegdeel", (0.0, 0.0, 10.0, 10.0))
    assert len(gdf) == 0 and gdf.crs.to_epsg() == 28992
    path = tmp_path / "e.parquet"
    nl._atomic_parquet(gdf, path)
    import geopandas as gpd

    assert gpd.read_parquet(path).crs.to_epsg() == 28992


class GdrSess:
    def __init__(self, total, count):
        self.total, self.count, self.queries = total, count, []

    def get(self, url, params=None, timeout=None):
        self.queries.append(params)
        if params.get("returnCountOnly"):
            return Resp({"count": self.count})
        lo = params["resultOffset"]
        hi = min(lo + params["resultRecordCount"], self.total)
        feats = [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [1.0, 2.0]},
                "properties": {"objectid": i},
            }
            for i in range(lo, hi)
        ]
        return Resp({"features": feats})


def test_fetch_gdr_paging(cfg):
    cfg = OmegaConf.merge(cfg, {"gdr": {"page": 500}})
    sess = GdrSess(1037, 1037)
    gdf = nl.fetch_gdr(sess, cfg, 30, (0, 0, 1000, 1000))
    assert len(gdf) == 1037 and gdf.crs.to_epsg() == 28992
    paged = [q for q in sess.queries if not q.get("returnCountOnly")]
    assert [q["resultOffset"] for q in paged] == [0, 500, 1000]
    assert paged[0]["geometry"] == "0,0,1000,1000" and paged[0]["f"] == "geojson"


def test_fetch_gdr_count_mismatch(cfg):
    with pytest.raises(RuntimeError):
        nl.fetch_gdr(GdrSess(1037, 1040), cfg, 30, (0, 0, 1000, 1000))
