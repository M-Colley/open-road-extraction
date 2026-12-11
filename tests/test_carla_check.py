"""CARLA check of the E-B6 export (orx.carla_check). No CARLA server is used."""

import json
import os
import socket
import subprocess

import numpy as np
import pandas as pd
import pytest
import shapely
from omegaconf import OmegaConf
from pyproj import Transformer

carla = pytest.importorskip("carla")

from orx import ablate, carla_check, export, lanes  # noqa: E402

RD = "EPSG:28992"
RD_X, RD_Y = Transformer.from_crs("EPSG:4326", RD, always_xy=True).transform(4.49, 52.06)


def t_junction():
    def line(*pts):
        return shapely.LineString([(RD_X + x, RD_Y + y) for x, y in pts])

    rows = [
        ("a", "1", "2", line((-100, 0), (0, 0)), 1, 1, np.nan, False),
        ("b", "2", "3", line((0, 0), (100, 0)), 2, 1, 3.0, False),
        ("c", "2", "4", line((0, 0), (0, 100)), 2, 0, 3.5, False),
    ]
    cols = ["way", "from_node", "to_node", "geometry", "lanes_fwd", "lanes_bwd"]
    return pd.DataFrame(rows, columns=[*cols, "width_m", "reverse"])


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    d = tmp_path_factory.mktemp("export")
    nod, edg = d / "n.xml", d / "e.xml"
    net, xodr = d / "export.net.xml", d / "export.xodr"
    export.plain_xml(t_junction(), RD, nod, edg)
    export.netconvert("--node-files", nod, "--edge-files", edg, "--proj.plain-geo", "--proj.utm",
                      "--output.original-names", "-o", net, "--opendrive-output", xodr)  # fmt: skip
    return net, xodr


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def cfg(port):
    return OmegaConf.create({"host": "127.0.0.1", "port": port, "timeout_s": 5, "ticks": 1})


# ---------------------------------------------------------------- parse


def test_round_trip_through_carla_keeps_every_edge(exported):
    net, xodr = exported
    cmap = carla.Map("t", xodr.read_text(encoding="utf-8"))
    roads = carla_check.carla_roads(cmap)
    assert list(roads.columns) == carla_check.ROAD_COLS
    cmp = carla_check.compare(roads, export.sumo_ids(xodr), carla_check.sumo_widths(net))
    assert len(cmp) == 5
    assert cmp.kept.all()
    assert (cmp.sections >= 1).all()
    assert (cmp.width_diff_m < 0.01).all()
    s = carla_check.summary(cmp)
    assert s["passed"] and s["roads"] == 5


def roads_frame(rows):
    return pd.DataFrame(rows, columns=carla_check.ROAD_COLS)


def test_compare_flags_a_section_with_a_lane_too_few():
    roads = roads_frame([("7", 0, 2, 3.0), ("7", 1, 1, 3.0)])
    cmp = carla_check.compare(roads, {"7": "a"}, {"a": [3.0, 3.0]})
    row = cmp.iloc[0]
    assert row.sections == 2 and not row.kept


def test_compare_edge_without_road():
    roads = roads_frame([("7", 0, 1, 3.0)])
    cmp = carla_check.compare(roads, {"7": "a"}, {"a": [3.0], "b": [3.0]}).set_index("edge")
    assert cmp.loc["a"].kept
    assert cmp.loc["b"].sections == 0 and not cmp.loc["b"].kept
    assert np.isnan(cmp.loc["b"].width_diff_m)


def test_compare_width_difference_is_the_maximum_over_sections():
    roads = roads_frame([("7", 0, 2, 3.1), ("7", 1, 2, 2.5), ("7", 2, 2, 3.0)])
    cmp = carla_check.compare(roads, {"7": "a"}, {"a": [3.0, 3.0]})
    assert cmp.width_diff_m.iloc[0] == pytest.approx(0.5)


def test_summary_of_an_empty_table_fails():
    cmp = carla_check.compare(roads_frame([]), {}, {})
    assert len(cmp) == 0
    assert not carla_check.summary(cmp)["passed"]


# ---------------------------------------------------------------- server


def test_server_check_without_server_is_not_run(monkeypatch, tmp_path):
    monkeypatch.delenv("ORX_CARLA_SERVER", raising=False)
    res, cmp = carla_check.server_check("<x/>", cfg(free_port()), {}, {}, tmp_path)
    assert res["status"] == "not run"
    assert cmp is None


def test_listening_follows_the_socket():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    port = s.getsockname()[1]
    try:
        assert carla_check.listening("127.0.0.1", port)
    finally:
        s.close()
    assert not carla_check.listening("127.0.0.1", port)


# ---------------------------------------------------------------- run


def stage(exported, tmp_path, monkeypatch):
    net, xodr = exported
    (tmp_path / "export.xodr").write_bytes(xodr.read_bytes())
    (tmp_path / "export.net.xml").write_bytes(net.read_bytes())
    monkeypatch.delenv("ORX_CARLA_SERVER", raising=False)
    monkeypatch.setattr(export, "export_dir", lambda: tmp_path)
    return OmegaConf.create({"carla": cfg(free_port())})


def test_run_writes_the_record_and_reruns_without_a_server(exported, tmp_path, monkeypatch):
    m = stage(exported, tmp_path, monkeypatch)
    check = carla_check.run(m)
    rec = json.loads((tmp_path / "carla_check.json").read_text())
    assert rec["parse"]["passed"] is True
    assert rec["server"]["status"] == "not run"
    assert rec["passed"] is False
    assert check["passed"] is False
    assert "check" in pd.read_csv(tmp_path / "carla_roads.csv").columns
    # the cache does not apply while the server check has not run
    assert carla_check.run(m)["server"]["status"] == "not run"


def test_run_without_export_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "export_dir", lambda: tmp_path)
    with pytest.raises(FileNotFoundError):
        carla_check.run(OmegaConf.create({"carla": cfg(free_port())}))


# ---------------------------------------------------------------- report and stage


def test_tables_hold_the_carla_rows(exported, tmp_path, monkeypatch):
    m = stage(exported, tmp_path, monkeypatch)
    rec = carla_check.run(m)
    empty = pd.DataFrame()
    out = lanes.tables(empty, empty, empty, None, rec)
    body = out["e_b6: carla"]
    assert "Client library, no server" in body and "Standalone mode" in body
    rows = [ln for ln in body.splitlines() if "Client library" in ln or "Standalone" in ln]
    assert len(rows) == 2
    assert "passed" in rows[0] and "not run" in rows[1]


def test_ablate_stage_carla_calls_the_check(monkeypatch):
    assert "carla" in ablate.STAGES
    m = OmegaConf.create({"name": "x", "carla": {"port": 1}})
    calls = []
    monkeypatch.setattr(ablate, "load_matrix", lambda name: m)
    monkeypatch.setattr(ablate, "runs", lambda m: [])
    monkeypatch.setattr(
        "orx.carla_check.run", lambda m, **k: calls.append("carla") or {"passed": False}
    )
    assert ablate.run("x") == ["carla"]
    assert calls == ["carla"]


def test_ablate_skips_carla_without_section(monkeypatch):
    m = OmegaConf.create({"name": "x", "experiments": [], "seeds": []})
    monkeypatch.setattr(ablate, "load_matrix", lambda name: m)
    monkeypatch.setattr(ablate, "runs", lambda m: [])

    def boom(*a, **k):
        raise AssertionError("must not run")

    monkeypatch.setattr("orx.carla_check.run", boom)
    assert ablate.run("x") == []


def test_server_check_never_uses_a_server_it_did_not_start(monkeypatch, tmp_path):
    """A server of another process on the configured port keeps its world: the check starts its
    own server on other ports and connects only to that one."""
    busy = socket.socket()
    busy.bind(("127.0.0.1", 0))
    busy.listen()
    port = busy.getsockname()[1]
    calls = {}

    class Proc:
        def poll(self):
            return None

    def start(exe, p, log_path):
        calls["start"] = p
        return Proc()

    def connect(host, p, timeout_s, proc):
        calls["connect"] = (host, p)
        raise RuntimeError("stop before the world request")

    monkeypatch.setenv("ORX_CARLA_SERVER", "CarlaUnreal.exe")
    monkeypatch.setattr(carla_check, "start_server", start)
    monkeypatch.setattr(carla_check, "connect", connect)
    monkeypatch.setattr(carla_check, "stop_server", lambda proc: calls.setdefault("stop", proc))
    try:
        with pytest.raises(RuntimeError, match="stop before"):
            carla_check.server_check("<x/>", cfg(port), {}, {}, tmp_path)
    finally:
        busy.close()
    assert calls["start"] > port
    assert calls["connect"] == (carla_check.HOST, calls["start"])
    assert isinstance(calls["stop"], Proc)


def test_free_port_skips_a_taken_streaming_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    taken = s.getsockname()[1]
    try:
        assert carla_check.free_port(taken - 1) > taken
    finally:
        s.close()


def test_start_server_runs_without_rendering(monkeypatch, tmp_path):
    seen = {}

    class FakePopen:
        def __init__(self, args, **kw):
            seen["args"], seen["kw"] = args, kw

    monkeypatch.setattr(carla_check.subprocess, "Popen", FakePopen)
    carla_check.start_server("CarlaUnreal.exe", 2100, tmp_path / "server.log")
    assert seen["args"] == ["CarlaUnreal.exe", "-nullrhi", "-nosound", "-carla-rpc-port=2100"]
    if os.name == "nt":
        assert seen["kw"]["creationflags"] & subprocess.BELOW_NORMAL_PRIORITY_CLASS
        assert seen["kw"]["creationflags"] & subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        assert seen["kw"]["start_new_session"] is True


def test_connect_makes_a_new_client_per_attempt(monkeypatch):
    class Client:
        made = 0

        def __init__(self, host, port):
            Client.made += 1
            self.up = Client.made >= 3  # the server listens from the third attempt on

        def set_timeout(self, seconds):
            pass

        def get_server_version(self):
            if not self.up:
                raise RuntimeError("No connection could be made: actively refused")
            return "1.0"

    monkeypatch.setattr(carla, "Client", Client)
    monkeypatch.setattr(carla_check.time, "sleep", lambda s: None)
    client, version = carla_check.connect(carla_check.HOST, 2100, 5.0, None)
    assert version == "1.0" and client.up and Client.made == 3


def test_stop_server_waits_for_the_engine_of_the_launcher(tmp_path):
    import sys
    import time

    import psutil

    marker = tmp_path / "engine_started"
    engine = f"import time; open({str(marker)!r}, 'w').close(); time.sleep(300)"
    launcher = (
        "import subprocess, sys, time; "
        f"subprocess.Popen([sys.executable, '-c', {engine!r}]); time.sleep(300)"
    )
    if os.name == "nt":
        kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    else:
        kw = {"start_new_session": True}
    proc = subprocess.Popen([sys.executable, "-c", launcher], **kw)
    deadline = time.monotonic() + 60
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.2)
    kids = psutil.Process(proc.pid).children(recursive=True)
    assert marker.exists() and kids
    carla_check.stop_server(proc)
    assert proc.poll() is not None
    assert not [k for k in kids if k.is_running() and k.status() != psutil.STATUS_ZOMBIE]
