"""CARLA check of the E-B6 export: CARLA 1.0 reads the OpenDRIVE file of `orx.export`.

The user asked for this check on 2026-12-10, after the preregistration of E-B6. The preregistered
pass criterion of the export stays the netconvert reimport (`orx.export`). Section 7.6 of the plan
asks that the file load in esmini or in CARLA standalone mode, and this stage runs the CARLA side.

Two checks find every exported road by the SUMO edge id that netconvert writes into it
(`orx.export.sumo_ids`):

1. `parse`: the CARLA client library builds the map from the file without a server
   (`carla.Map(name, xodr)`).
2. `server`: a CARLA server generates a world from the file in standalone mode
   (`Client.generate_opendrive_world` with CARLA's default generation parameters). A vehicle then
   spawns above the middle of the longest road and must settle on the generated road surface.

Both compare the driving lanes of every road with the lanes of its SUMO edge: the lane count of
every lane section, and the lane width at the middle of each section. A check passes when every
road keeps its lane count; the server check also needs the settled vehicle. The server check starts
the server that `ORX_CARLA_SERVER` names (the CarlaUnreal executable of a CARLA package) on the
first free ports from `carla.port` on, and stops it afterwards. Without `ORX_CARLA_SERVER` it
records `not run`. It connects only to the ports of the server that it started. On 2026-12-10 an
earlier version found port 2000 taken by the CARLA server of another experiment, connected to
it, and replaced that server's world. The ports now start at 2100, away from the CARLA default
2000, so that the clients of other experiments do not reach this server either.

The server runs with `-nullrhi`, without rendering, because the check uses no camera. Without
rendering the server needs no GPU. It runs at below-normal CPU priority, so that other work on
the machine keeps the processor. `connect` makes a new client for every attempt, because a
`carla.Client` whose first connection was refused keeps failing after the server listens. On
2026-12-11 two runs failed for this reason before `connect` changed.

`orx ablate --matrix e_b6 --stage carla` writes `data/lanes/export/carla_check.json`,
`carla_roads.csv`, and `carla_server.log`.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig

log = logging.getLogger(__name__)
VERSION = 3  # stored in carla_check.json; a check of another version runs again
ROAD_COLS = ["road", "section", "lanes", "width_m"]


def sumo_widths(net_path: Path) -> dict[str, list[float]]:
    """The lane widths of every normal edge of a SUMO network."""
    import sumolib

    net = sumolib.net.readNet(str(net_path))
    return {
        e.getID(): [ln.getWidth() for ln in e.getLanes()]
        for e in net.getEdges()
        if e.getFunction() != "internal"
    }


def carla_roads(cmap) -> pd.DataFrame:
    """Per lane section of every road outside junctions of a CARLA map: the number of driving
    lanes and their mean width at the middle of the section."""
    import carla

    rows = []
    for r in cmap.get_roads():
        if r.is_junction:
            continue
        for s in r.get_sections():
            lanes = [ln for ln in s.get_lanes() if ln.type == carla.LaneType.Driving]
            mid = s.s_start + s.length / 2
            w = [ln.get_width(mid) for ln in lanes]
            rows.append((str(r.id), int(s.id), len(lanes), float(np.mean(w)) if w else np.nan))
    return pd.DataFrame(rows, columns=ROAD_COLS)


def compare(
    roads: pd.DataFrame, ids: dict[str, str], widths: dict[str, list[float]]
) -> pd.DataFrame:
    """Per exported edge: its road, the number of lane sections in CARLA, whether every section
    holds the edge's lane count, and the largest absolute difference of the mean lane width."""
    road_of = {v: k for k, v in ids.items()}
    by_road = dict(iter(roads.groupby("road")))
    rows = []
    for eid, w in sorted(widths.items()):
        road = road_of.get(eid)
        g = by_road.get(road)
        if g is None:
            rows.append((eid, road, len(w), 0, False, np.nan))
            continue
        diff = float(np.abs(g.width_m.to_numpy() - np.mean(w)).max())
        rows.append((eid, road, len(w), len(g), bool((g.lanes == len(w)).all()), diff))
    cols = ["edge", "road", "lanes", "sections", "kept", "width_diff_m"]
    return pd.DataFrame(rows, columns=cols)


def summary(cmp: pd.DataFrame) -> dict:
    kept = int(cmp.kept.sum())
    return {
        "roads": len(cmp),
        "kept_lane_count": kept,
        "max_width_diff_m": float(cmp.width_diff_m.max()) if len(cmp) else float("nan"),
        "passed": bool(len(cmp)) and kept == len(cmp),
    }


def listening(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


HOST = "127.0.0.1"  # the check only talks to a server that it starts on this machine


def free_port(start: int, tries: int = 100) -> int:
    """The first base port from `start` on, in steps of 3, where the RPC port and the two ports
    after it (streaming and secondary server) are free."""
    for p in range(start, start + 3 * tries, 3):
        if not any(listening(HOST, q) for q in (p, p + 1, p + 2)):
            return p
    raise RuntimeError(f"no free CARLA ports from {start} on")


def start_server(exe: str, port: int, log_path: Path) -> subprocess.Popen:
    """Start a CARLA server without rendering and sound. The process gets its own group, so
    `stop_server` also ends the engine process that the launcher starts. On Windows the engine
    inherits the below-normal priority of the launcher."""
    args = [exe, "-nullrhi", "-nosound", f"-carla-rpc-port={port}"]
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        kw = {"creationflags": flags}
    else:
        kw = {"start_new_session": True}
    with log_path.open("w", encoding="utf-8") as f:
        return subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT, **kw)


def stop_server(proc: subprocess.Popen) -> None:
    """End the launcher and the engine that it started, and wait up to 120 s for both to exit.
    On 2026-12-11 the engine still held its ports when `taskkill` returned."""
    import psutil

    if proc.poll() is not None:
        return
    try:
        kids = psutil.Process(proc.pid).children(recursive=True)
    except psutil.Error:
        kids = []
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
    psutil.wait_procs(kids, timeout=120)


def connect(host: str, port: int, timeout_s: float, proc: subprocess.Popen | None):
    """A client of a server that answers, waiting up to `timeout_s` for a starting server. Every
    attempt makes a new client: in CARLA 1.0, a client whose first connection was refused keeps
    reporting the refused connection after the server listens."""
    import carla

    t0 = time.monotonic()
    while True:
        client = carla.Client(host, port)
        client.set_timeout(10.0)
        try:
            version = client.get_server_version()
            break
        except RuntimeError:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"the CARLA server exited with {proc.returncode}") from None
            if time.monotonic() - t0 > timeout_s:
                raise TimeoutError(f"no CARLA server answered within {timeout_s:.0f} s") from None
            time.sleep(5)
    client.set_timeout(timeout_s)
    return client, version


def settle(world, cmap, ticks: int) -> dict:
    """Spawn the first four-wheeled vehicle blueprint 0.5 m above the middle of the first
    driving lane of the longest road, tick the world in synchronous mode, and report the height
    of the vehicle above the lane. A vehicle that falls through a missing road surface ends far
    below it."""
    import carla

    old = world.get_settings()
    new = world.get_settings()
    new.synchronous_mode, new.fixed_delta_seconds = True, 0.05
    world.apply_settings(new)
    actor = None
    try:
        road = max((r for r in cmap.get_roads() if not r.is_junction), key=lambda r: r.length)
        sec = road.get_section_at(road.length / 2)
        lane = next(ln for ln in sec.get_lanes() if ln.type == carla.LaneType.Driving)
        wp = cmap.get_waypoint_xodr(road.id, lane.id, road.length / 2)
        bps = sorted(world.get_blueprint_library().filter("vehicle.*"), key=lambda b: b.id)
        key = "number_of_wheels"
        bp = next(b for b in bps if b.has_attribute(key) and b.get_attribute(key).as_int() == 4)
        tf = carla.Transform(wp.transform.location + carla.Location(z=0.5), wp.transform.rotation)
        actor = world.try_spawn_actor(bp, tf)
        if actor is None:
            return {"vehicle": bp.id, "road": road.id, "spawned": False, "on_road": False}
        for _ in range(ticks):
            world.tick()
        dz = actor.get_location().z - wp.transform.location.z
        return {"vehicle": bp.id, "road": road.id, "spawned": True, "height_m": round(dz, 3),
                "on_road": bool(abs(dz) < 1.0)}  # fmt: skip
    finally:
        if actor is not None:
            actor.destroy()
        world.apply_settings(old)


def server_check(
    xodr_text: str, c: DictConfig, ids: dict, widths: dict, out: Path
) -> tuple[dict, pd.DataFrame | None]:
    """The standalone-mode check on a CARLA server that this function starts and stops; `not
    run` without `ORX_CARLA_SERVER`."""
    import carla

    exe = os.environ.get("ORX_CARLA_SERVER")
    if not exe:
        return {"status": "not run", "reason": "no server: set ORX_CARLA_SERVER"}, None
    port, timeout_s = free_port(int(c.port)), float(c.timeout_s)
    proc = start_server(exe, port, out / "carla_server.log")
    try:
        client, version = connect(HOST, port, timeout_s, proc)
        t0 = time.monotonic()
        world = client.generate_opendrive_world(xodr_text, carla.OpendriveGenerationParameters())
        load_s = time.monotonic() - t0
        cmap = world.get_map()
        cmp = compare(carla_roads(cmap), ids, widths)
        res = {"server": version, "port": port, "load_s": round(load_s, 1), **summary(cmp)}
        res["roads_total"] = len(cmap.get_roads())
        res["vehicle"] = settle(world, cmap, int(c.ticks))
        ok = res["passed"] and res["vehicle"]["on_road"]
        res["status"] = "passed" if ok else "failed"
        return res, cmp
    finally:
        stop_server(proc)


def run(m: DictConfig, force: bool = False) -> dict:
    """The `carla` stage of `orx ablate`."""
    from importlib.metadata import version

    import carla

    from orx.export import export_dir, sumo_ids
    from orx.lanes import file_hash

    out = export_dir()
    xodr, net, path = out / "export.xodr", out / "export.net.xml", out / "carla_check.json"
    if not xodr.is_file():
        raise FileNotFoundError(f"{xodr} is missing; run the export stage first")
    settings = {"version": VERSION, "xodr": file_hash(xodr), "carla": version("carla")}
    if path.is_file() and not force:
        old = json.loads(path.read_text())
        if old.get("settings") == settings and old["server"]["status"] != "not run":
            return old
    text = xodr.read_text(encoding="utf-8")
    ids, widths = sumo_ids(xodr), sumo_widths(net)
    t0 = time.monotonic()
    cmap = carla.Map("export", text)
    parse_s = time.monotonic() - t0
    cmp = compare(carla_roads(cmap), ids, widths)
    parse = {**summary(cmp), "roads_total": len(cmap.get_roads()), "seconds": round(parse_s, 2)}
    try:
        server, server_cmp = server_check(text, m.carla, ids, widths, out)
    except Exception as e:  # the record keeps the failure; the stage itself goes on
        log.exception("CARLA server check failed")
        server, server_cmp = {"status": "failed", "error": f"{type(e).__name__}: {e}"}, None
    tables = [cmp.assign(check="parse")]
    if server_cmp is not None:
        tables.append(server_cmp.assign(check="server"))
    pd.concat(tables).to_csv(out / "carla_roads.csv", index=False, lineterminator="\n")
    check = {"settings": settings, "parse": parse, "server": server}
    check["passed"] = bool(parse["passed"] and server["status"] == "passed")
    path.write_text(json.dumps(check, indent=2))
    log.info("CARLA check: %s", check)
    return check
