"""Screenshots of the phone page (Live / Map / Report) for a recorded mission.

If no simulation is running, it starts the world server and replays the mission's saved
report + last VTX frame into it, so the phone page shows that mission's real results.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.cdp import CDP, launch  # noqa: E402

BASE = "http://127.0.0.1:8080"


def _up():
    try:
        return urllib.request.urlopen(BASE + "/api/scene", timeout=2).status == 200
    except Exception:
        return False


def _post(path, data, ctype="application/json"):
    body = data if isinstance(data, bytes) else json.dumps(data).encode()
    urllib.request.urlopen(urllib.request.Request(BASE + path, data=body, headers={"Content-Type": ctype}), timeout=5).read()


async def capture(sess: Path, port=9334):
    server = None
    if not _up():
        server = subprocess.Popen([sys.executable, "-m", "world.server"], cwd=ROOT,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(120):
            if _up():
                break
            time.sleep(1)
        t0 = json.loads(open(sess / "telemetry.jsonl").readline())["t"]
        reps = sorted(p for p in (ROOT / "missions").glob("*/report.json") if p.stat().st_mtime > t0)
        rep = json.loads(reps[0].read_text())
        _post("/brain/status", {"phase": "COMPLETE", "gimbal_pitch": -20, "perimeter": rep["geo"],
                                "stats": rep["summary"], "log": []})
        _post("/brain/report", {"summary": rep["summary"], "geo": rep["geo"], "events": rep["events"]})
        vtx = sorted((sess / "vtx").glob("*.jpg"))
        if vtx:
            _post("/vtx/frame", vtx[-1].read_bytes(), "image/jpeg")
    proc, ws = launch(BASE + "/mobile", 412, 915, port=port)
    try:
        async with CDP(ws) as m:
            await m.call("Emulation.setDeviceMetricsOverride", width=412, height=915, deviceScaleFactor=2, mobile=True)
            await m.call("Page.reload")
            await asyncio.sleep(6)
            if server:  # replayed mission: no live link, show the last received VTX frame
                await m.eval("const s=document.createElement('style'); s.textContent='#nosig{display:none!important}';"
                             "document.head.appendChild(s); document.getElementById('feed').src='/vtx.jpg'")
            for tab in ("live", "map", "report"):
                await m.eval(f"document.querySelector('.tabs [data-t={tab}]').click(); window.scrollTo(0, 0)")
                await asyncio.sleep(5 if tab == "map" else 1.5)
                (sess / f"phone_{tab}.jpg").write_bytes(await m.screenshot_jpeg(90))
    finally:
        proc.terminate()
        if server:
            server.terminate()
    print(f"[phone] screenshots saved in {sess}")


if __name__ == "__main__":
    asyncio.run(capture(Path(sys.argv[1])))
