"""World simulator + ground bridge.

* Runs the wildfire physics and the thermal-camera sensor model (world truth).
* Listens to ArduPilot SITL (SERIAL1) for the vehicle's TRUE state to drive the 3D view.
* Serves the photoreal 3D world (CesiumJS + Google Photorealistic 3D Tiles) on /
  and the 'phone connected to VTX receiver' page on /mobile.
* Acts as the sim-only camera driver for the brain (/sim/thermal, /sim/rgb) and
  as the analog VTX link (/vtx/frame in from the Pi, /vtx.mjpg out to the phone).
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
from aiohttp import web, WSMsgType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MAVLINK20", "1")

from pymavlink import mavutil  # noqa: E402

from common.geo import LocalFrame  # noqa: E402
from common.geodata import resolve_home, terrain_tile  # noqa: E402
from world.scene import Scene  # noqa: E402
from world.drone_glb import build_glb  # noqa: E402
from world.fire_model import BURNED, BURNING, FireModel  # noqa: E402
from world.thermal_render import ThermalCamera  # noqa: E402

CFG = json.loads((ROOT / "config.json").read_text())
HOME = resolve_home(CFG)
FRAME = LocalFrame(HOME["lat"], HOME["lon"], HOME["alt_amsl"])
STATIC = Path(__file__).parent / "static"


class TerrainServer:
    """Answers ArduPilot's TERRAIN_REQUEST with heights from the free DEM (like a GCS does).

    With the data, SITL's physics uses the real ground (SIM_TERRAIN=1): the simulated drone can no
    longer fly 'through' hills, and AP_Terrain on the vehicle knows the terrain like the real H743 would."""

    LOC_SCALE = 0.011131884502145034   # metres per 1e-7 degree of latitude (ArduPilot Location)

    def __init__(self, home, radius_m=7000.0, z=13):
        from common.geodata import Elevation
        d_lat = radius_m / 111320.0
        d_lon = d_lat / math.cos(math.radians(home["lat"]))
        self.elev = Elevation(home["lat"] - d_lat, home["lon"] - d_lon, home["lat"] + d_lat, home["lon"] + d_lon, z=z)
        self.sent = 0

    def heights(self, lat_e7, lon_e7, spacing, gridbit):
        ix, iy = (gridbit // 8) * 4, (gridbit % 8) * 4
        xs, ys = np.meshgrid(np.arange(4) + ix, np.arange(4) + iy, indexing="ij")   # x = north, y = east
        north, east = xs * spacing, ys * spacing
        lat = (lat_e7 + north / self.LOC_SCALE) * 1e-7
        lon = (lon_e7 + east / self.LOC_SCALE / np.cos(np.radians(lat))) * 1e-7
        h = self.elev(lat.ravel(), lon.ravel())
        return [int(round(float(v))) for v in np.ravel(h)]

    def handle(self, m, msg):
        for gridbit in range(56):
            if msg.mask & (1 << gridbit):
                m.mav.terrain_data_send(msg.lat, msg.lon, msg.grid_spacing, gridbit,
                                        self.heights(msg.lat, msg.lon, msg.grid_spacing, gridbit))
                self.sent += 1


class Vehicle:
    """True vehicle state from SITL (SIMSTATE = ground truth, GLOBAL_POSITION_INT = EKF)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.s = dict(lat=HOME["lat"], lon=HOME["lon"], alt=HOME["alt_amsl"], rel_alt=0.0,
                      roll=0.0, pitch=0.0, yaw=HOME["heading"], gs=0.0, vz=0.0,
                      mode="--", armed=False, batt_pct=100, volt=0.0, connected=False,
                      gps_fix=0, sats=0, msgs=[])
        self.terrain = None

    def run(self, url):
        while True:
            try:
                m = mavutil.mavlink_connection(url, source_system=254, autoreconnect=True)
                m.wait_heartbeat(timeout=30)
                if not m.target_system:
                    raise TimeoutError("no heartbeat")
                m.mav.request_data_stream_send(m.target_system, m.target_component,
                                               mavutil.mavlink.MAV_DATA_STREAM_ALL, 15, 1)
                with self.lock:
                    self.s["connected"] = True
                last_req = time.time()
                while True:
                    msg = m.recv_match(blocking=True, timeout=2)
                    if time.time() - last_req > 10:
                        m.mav.request_data_stream_send(m.target_system, m.target_component,
                                                       mavutil.mavlink.MAV_DATA_STREAM_ALL, 15, 1)
                        last_req = time.time()
                    if msg is None:
                        continue
                    self._handle(m, msg)
            except Exception as e:  # SITL not up yet / restarted
                with self.lock:
                    self.s["connected"] = False
                print(f"[world] MAVLink monitor waiting for SITL ({e})")
                time.sleep(2)

    def _handle(self, m, msg):
        t = msg.get_type()
        if t == "TERRAIN_REQUEST":
            if self.terrain is None:
                try:
                    self.terrain = TerrainServer(HOME)
                except Exception as e:
                    print(f"[world] terrain server unavailable: {e}")
                    self.terrain = False
            if self.terrain:
                self.terrain.handle(m, msg)
            return
        if t == "TERRAIN_REPORT":
            with self.lock:
                self.s["terrain"] = {"pending": msg.pending, "loaded": msg.loaded,
                                     "terrain_h": round(msg.terrain_height, 1), "agl": round(msg.current_height, 1)}
            return
        with self.lock:
            s = self.s
            if t == "SIMSTATE":
                s["lat"], s["lon"] = msg.lat / 1e7, msg.lng / 1e7
                s["roll"], s["pitch"] = math.degrees(msg.roll), math.degrees(msg.pitch)
                s["yaw"] = math.degrees(msg.yaw) % 360
                s["_simstate"] = time.time()
            elif t == "GLOBAL_POSITION_INT":
                s["alt"] = msg.alt / 1000.0
                s["rel_alt"] = msg.relative_alt / 1000.0
                s["vz"] = -msg.vz / 100.0
                if time.time() - s.get("_simstate", 0) > 1:
                    s["lat"], s["lon"] = msg.lat / 1e7, msg.lon / 1e7
            elif t == "ATTITUDE" and time.time() - s.get("_simstate", 0) > 1:
                s["roll"], s["pitch"] = math.degrees(msg.roll), math.degrees(msg.pitch)
                s["yaw"] = math.degrees(msg.yaw) % 360
            elif t == "VFR_HUD":
                s["gs"] = msg.groundspeed
            elif t == "SYS_STATUS":
                s["batt_pct"], s["volt"] = msg.battery_remaining, msg.voltage_battery / 1000
            elif t == "GPS_RAW_INT":
                s["gps_fix"], s["sats"] = msg.fix_type, msg.satellites_visible
            elif t == "HEARTBEAT" and msg.get_srcSystem() == m.target_system and msg.get_srcComponent() == 1:
                s["armed"] = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                s["mode"] = mavutil.mode_string_v10(msg)
            elif t == "STATUSTEXT":
                s["msgs"] = (s["msgs"] + [msg.text])[-8:]

    def snapshot(self):
        with self.lock:
            return {k: v for k, v in self.s.items() if not k.startswith("_")}


class World:
    def __init__(self):
        t0 = time.time()
        print("[world] simulating fire pre-burn ...")
        self.scene = Scene(CFG, FRAME)
        self.fire = FireModel(CFG, FRAME, self.scene)
        fe, fn = FRAME.to_enu(CFG["fire"]["ignition"]["lat"], CFG["fire"]["ignition"]["lon"])
        self.thermal = ThermalCamera(CFG["cameras"]["thermal"], self.fire, (fe / 2, fn / 2), scene=self.scene)
        print(f"[world] fire ready ({time.time() - t0:.1f}s), burned area "
              f"{self.fire.burned_area_m2():.0f} m2")
        self.vehicle = Vehicle()
        self.brain_status = {"phase": "BOOT", "gimbal_pitch": -20.0, "log": []}
        self.report = None
        self.rgb_jpeg = None
        self.rgb_time = 0.0
        self.vtx_jpeg = None
        self.vtx_event = asyncio.Event()
        self.viewers: set[web.WebSocketResponse] = set()
        self.fire_geo = {"emitters": [], "burned": [], "active": []}
        self.glb = build_glb()
        self.fire_lock = threading.Lock()
        self.burn_rgba = self.fire.burn_rgba()

    # ---------------------------------------------------------------- loops
    async def fire_loop(self):
        def advance():
            with self.fire_lock:
                f = self.fire
                f.advance_realtime()
                em = f.emitters()
                if em:
                    a = np.array(em)
                    e, n = FRAME.to_enu(a[:, 0], a[:, 1])
                    hs = self.scene.terrain.height(e, n) + FRAME.alt0
                    em = [x + [round(float(h), 2)] for x, h in zip(em, hs)]
                tr = f.truth()
                ce, cn = FRAME.to_enu(*tr["centroid"])
                tr["centroid_h"] = round(float(self.scene.terrain.height(np.array([ce]), np.array([cn]))[0]) + FRAME.alt0, 2)
                self.burn_rgba = f.burn_rgba()
                return {"emitters": em,
                        "burned": f.contours_ll(f.state == BURNED, 3.0),
                        "active": f.contours_ll(f.state == BURNING, 2.0),
                        "truth": tr}

        while True:
            geo = await asyncio.to_thread(advance)
            self.fire_geo = geo
            await self.broadcast({"type": "fire", **geo})
            await asyncio.sleep(2.0)

    async def pose_loop(self):
        while True:
            v = self.vehicle.snapshot()
            await self.broadcast({"type": "pose", "v": v, "brain": self._brain_brief()})
            await asyncio.sleep(0.1)

    def _brain_brief(self):
        b = self.brain_status
        return {k: b.get(k) for k in ("phase", "gimbal_pitch", "detection", "perimeter",
                                      "stats", "log", "target")}

    async def broadcast(self, obj):
        if not self.viewers:
            return
        data = json.dumps(obj)
        for ws in list(self.viewers):
            try:
                await ws.send_str(data)
            except Exception:
                self.viewers.discard(ws)


W: World | None = None


# -------------------------------------------------------------------- routes
async def index(_):
    return web.FileResponse(STATIC / "index.html")


async def mobile(_):
    return web.FileResponse(STATIC / "mobile.html")


async def api_config(_):
    return web.json_response({
        "google_maps_api_key": CFG.get("google_maps_api_key", ""),
        "cesium_ion_token": CFG.get("cesium_ion_token", ""),
        "home": HOME, "fire": CFG["fire"], "mission": CFG["mission"], "cameras": CFG["cameras"],
        "ground_home": W.scene.ground_home,
        "fire_grid": {"e0": W.fire.e0, "n0": W.fire.n0, "size": W.fire.n * W.fire.cell, "n": W.fire.n},
    })


async def api_scene(_):
    return web.json_response(W.scene.client_json())


async def trees_glb(_):
    return web.Response(body=W.scene.trees_glb, content_type="model/gltf-binary",
                        headers={"Cache-Control": "max-age=3600"})


async def burnmask(_):
    return web.Response(body=W.burn_rgba, content_type="application/octet-stream",
                        headers={"Cache-Control": "no-cache"})


async def terrain_proxy(request):
    """Free AWS Terrain Tiles, proxied + cached on disk (no API key)."""
    z, x, y = (int(request.match_info[k]) for k in ("z", "x", "y"))
    try:
        data = await asyncio.to_thread(terrain_tile, z, x, y)
    except Exception:
        return web.Response(status=404)
    return web.Response(body=data, content_type="image/png", headers={"Cache-Control": "max-age=86400"})


async def drone_glb(_):
    return web.Response(body=W.glb, content_type="model/gltf-binary")


async def ws_viewer(request):
    ws = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024)
    await ws.prepare(request)
    W.viewers.add(ws)
    await ws.send_str(json.dumps({"type": "fire", **W.fire_geo}))
    async for msg in ws:
        if msg.type == WSMsgType.BINARY:  # FPV (Pi camera) frame rendered by the 3D view
            W.rgb_jpeg, W.rgb_time = msg.data, time.time()
        elif msg.type == WSMsgType.ERROR:
            break
    W.viewers.discard(ws)
    return ws


async def sim_thermal(request):
    """Sim-only camera driver: render the thermal sensor from the TRUE vehicle pose."""
    g = float(request.query.get("gimbal", "-45"))
    v = W.vehicle.snapshot()
    t_state = W.vehicle.s.get("_simstate", time.time())     # when this true vehicle state was measured
    e, n, u = FRAME.to_enu(v["lat"], v["lon"], v["alt"])
    def render():
        with W.fire_lock:
            # tilt-only servo gimbal: vehicle roll is NOT stabilised, pitch is (with servo lag)
            return W.thermal.render((float(e), float(n), float(u)), v["yaw"], g, roll=v["roll"], pitch=v["pitch"])
    img = await asyncio.to_thread(render)
    return web.Response(body=img.astype(np.float16).tobytes(), content_type="application/octet-stream",
                        headers={"X-Shape": f"{img.shape[0]},{img.shape[1]}", "X-Time": str(t_state)})


async def sim_rgb(_):
    if W.rgb_jpeg is None or time.time() - W.rgb_time > 3:
        return web.Response(status=204)
    return web.Response(body=W.rgb_jpeg, content_type="image/jpeg")


async def brain_status(request):
    W.brain_status = await request.json()
    return web.json_response({"ok": True})


async def brain_report(request):
    W.report = await request.json()
    await W.broadcast({"type": "report", "report": W.report})
    return web.json_response({"ok": True})


async def api_fire(_):
    """Current fire state (flame emitters with ground height, burned / active polygons, truth)."""
    return web.json_response(W.fire_geo)


async def api_report(_):
    return web.json_response({"report": W.report, "status": W.brain_status,
                              "vehicle": W.vehicle.snapshot(), "truth": W.fire_geo.get("truth")})


REC_DIR = Path(os.environ.get("FIRESIM_REC_DIR", str(ROOT / "recordings" / "current")))


async def rec_frame(request):
    """Frames captured by the 3D page in ?rec=1 mode (used to build the mission video)."""
    data = await request.read()
    t = request.headers.get("X-T", str(int(time.time() * 1000)))
    src = request.headers.get("X-Src", "main")
    d = REC_DIR / "frames"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{t}_{src}.jpg").write_bytes(data)
    return web.Response(text="ok")


async def vtx_in(request):
    W.vtx_jpeg = await request.read()
    W.vtx_event.set()
    W.vtx_event = asyncio.Event()
    return web.Response(text="ok")


async def vtx_mjpeg(request):
    resp = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame",
                                       "Cache-Control": "no-cache"})
    await resp.prepare(request)
    try:
        while True:
            ev = W.vtx_event
            try:
                await asyncio.wait_for(ev.wait(), 2.0)
            except asyncio.TimeoutError:
                pass
            if W.vtx_jpeg:
                await resp.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(W.vtx_jpeg)).encode() + b"\r\n\r\n" + W.vtx_jpeg + b"\r\n")
    except (ConnectionResetError, asyncio.CancelledError):
        pass
    return resp


async def vtx_jpg(_):
    if not W.vtx_jpeg:
        return web.Response(status=204)
    return web.Response(body=W.vtx_jpeg, content_type="image/jpeg", headers={"Cache-Control": "no-cache"})


async def on_startup(app):
    global W
    W = World()
    threading.Thread(target=W.vehicle.run, args=(CFG["links"]["world_mavlink"],), daemon=True).start()
    app["tasks"] = [asyncio.create_task(W.fire_loop()), asyncio.create_task(W.pose_loop())]


def main():
    (ROOT / "missions").mkdir(exist_ok=True)
    app = web.Application(client_max_size=16 * 1024 * 1024)
    app.on_startup.append(on_startup)
    app.add_routes([
        web.get("/", index), web.get("/mobile", mobile), web.get("/api/config", api_config),
        web.get("/drone.glb", drone_glb), web.get("/ws", ws_viewer),
        web.post("/rec/frame", rec_frame),
        web.get("/api/scene", api_scene), web.get("/trees.glb", trees_glb), web.get("/api/burnmask", burnmask),
        web.get("/tiles/terrain/{z}/{x}/{y}.png", terrain_proxy),
        web.get("/sim/thermal", sim_thermal), web.get("/sim/rgb", sim_rgb),
        web.post("/brain/status", brain_status), web.post("/brain/report", brain_report),
        web.get("/api/report", api_report), web.get("/api/fire", api_fire), web.post("/vtx/frame", vtx_in),
        web.get("/vtx.mjpg", vtx_mjpeg), web.get("/vtx.jpg", vtx_jpg),
        web.static("/static", STATIC), web.static("/missions", ROOT / "missions", show_index=True),
    ])
    port = CFG["links"]["http_port"]
    print(f"[world] 3D world:   http://localhost:{port}/")
    print(f"[world] phone/VTX:  http://<this-PC-IP>:{port}/mobile")
    web.run_app(app, host="0.0.0.0", port=port, print=None)


if __name__ == "__main__":
    main()
