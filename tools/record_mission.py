"""Runs a full mission and records it for the video.

* starts SITL + world + brain (run_sim.py)
* opens the 3D world in headless Chrome (?rec=1 -> page streams clean 3D frames to the server)
* directs the camera (pad / chase / wide / Pi-cam / cinematic orbit) based on the mission phase
* logs telemetry + VTX frames, and at the end screenshots the phone page
Then call tools/make_video.py <session dir>.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.cdp import CDP, launch  # noqa: E402

BASE = "http://127.0.0.1:8080"


def get(path, timeout=2):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return r.status, r.read()


class Director:
    """Chooses the camera for the current moment of the mission."""

    def __init__(self):
        self.phase, self.phase_t = None, time.time()
        self.det_t = None
        self.view = None

    def pick(self, phase, st, veh):
        now = time.time()
        if phase != self.phase:
            self.phase, self.phase_t = phase, now
        dt = now - self.phase_t
        if st.get("detection") and self.det_t is None:
            self.det_t = now
        if phase in (None, "BOOT", "CONNECT", "PREFLIGHT"):
            return "pad"
        if phase == "TAKEOFF":
            return "pad" if dt < 7 else "chase"
        if phase == "TRANSIT":
            if self.det_t and now - self.det_t < 9:
                return "fpv"
            if self.det_t:
                return "cine"
            return "wide" if 22 < dt < 36 else "chase"
        if phase == "SURVEY":
            cyc = [("cine", 35), ("chase", 25), ("fpv", 14), ("top", 22), ("wide", 22)]
            t = dt % sum(d for _, d in cyc)
            for v, d in cyc:
                if t < d:
                    return v
                t -= d
        if phase == "RTL":
            return "wide" if 35 < dt < 50 else "chase"
        if phase == "LANDING":
            return "pad" if veh.get("rel_alt", 99) < 14 else "chase"
        return "pad"


async def main():
    sess = ROOT / "recordings" / time.strftime("%Y%m%d_%H%M%S")
    (sess / "vtx").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, FIRESIM_REC_DIR=str(sess), PYTHONUNBUFFERED="1")
    log = open(sess / "run.log", "w")
    sim = subprocess.Popen([sys.executable, "run_sim.py", "--no-browser", "--brain-delay", "45"],
                           cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(f"[rec] session {sess}")
    chrome = None
    try:
        for _ in range(180):
            try:
                if get("/api/scene")[0] == 200:
                    break
            except Exception:
                pass
            await asyncio.sleep(1)
        chrome, ws = launch(BASE + "/?rec=1", 1280, 720)
        async with CDP(ws) as c:
            await c.call("Emulation.setDeviceMetricsOverride", width=1280, height=720, deviceScaleFactor=1, mobile=False)
            await c.call("Page.reload")
            director = Director()
            tele = open(sess / "telemetry.jsonl", "w")
            fire_log = open(sess / "fire.jsonl", "w")
            last_fire = 0.0
            (sess / "world_config.json").write_bytes(get("/api/config")[1])
            done_t, cur_view = None, None
            t_start = time.time()
            while True:
                t = time.time()
                try:
                    _, body = get("/api/report")
                    rep = json.loads(body)
                except Exception:
                    await asyncio.sleep(0.5)
                    continue
                st, veh = rep.get("status") or {}, rep.get("vehicle") or {}
                phase = st.get("phase")
                view = director.pick(phase, st, veh)
                if view != cur_view:
                    try:
                        await c.eval(f"window.__rec && window.__rec.setView('{view}')")
                        cur_view = view
                        print(f"[rec] {phase:10s} camera -> {view}")
                    except Exception:
                        pass
                tele.write(json.dumps({"t": t, "phase": phase, "view": cur_view, "vehicle": veh,
                                       "gimbal": st.get("gimbal_pitch"),
                                       "stats": st.get("stats"), "detection": st.get("detection"),
                                       "truth": rep.get("truth"), "log": (st.get("log") or [])[-3:]}) + "\n")
                try:
                    code, jpg = get("/vtx.jpg")
                    if code == 200 and jpg:
                        (sess / "vtx" / f"{int(t * 1000)}.jpg").write_bytes(jpg)
                except Exception:
                    pass
                if t - last_fire > 2.0:  # fire timeline for re-rendering the mission in Unreal Engine
                    try:
                        fire = json.loads(get("/api/fire")[1])
                        fire_log.write(json.dumps({"t": t, "emitters": fire.get("emitters"), "burned": fire.get("burned"),
                                                   "active": fire.get("active"), "truth": fire.get("truth")}) + "\n")
                        last_fire = t
                    except Exception:
                        pass
                if phase == "COMPLETE" and done_t is None:
                    done_t = t
                if done_t and t - done_t > 10:
                    break
                if t - t_start > 40 * 60:
                    print("[rec] timeout")
                    break
                await asyncio.sleep(max(0.0, 0.2 - (time.time() - t)))
            tele.close()
            fire_log.close()
        chrome.terminate()
        chrome = None
        # phone page screenshots (Live / Map / Report) while the simulation is still up
        try:
            from tools.phone_shots import capture
            await capture(sess)
        except Exception as e:
            print(f"[rec] phone screenshots failed ({e}); run: python tools/phone_shots.py {sess}")
    finally:
        if chrome:
            chrome.terminate()
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(sim.pid)], capture_output=True)
        log.close()
    print(f"[rec] done -> {sess}")
    return sess


if __name__ == "__main__":
    asyncio.run(main())
