"""One-click launcher: ArduPilot SITL (H743 stand-in) + world simulator + RPi5 brain.

    .venv\\Scripts\\python.exe run_sim.py            # full mission
    .venv\\Scripts\\python.exe run_sim.py --no-brain # just world + SITL (fly with Mission Planner/QGC on tcp 5763)
"""
import argparse
import json
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-brain", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--brain-delay", type=float, default=20, help="seconds to let you open the 3D view first")
    a = ap.parse_args()
    cfg = json.loads((ROOT / "config.json").read_text())
    sys.path.insert(0, str(ROOT))
    from common.geodata import resolve_home
    h = resolve_home(cfg)
    print(f"[run] home {h['lat']:.6f},{h['lon']:.6f} ground {h['alt_amsl']} m AMSL (free DEM)")
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    procs = []

    sitl_dir = ROOT / "sitl"
    defaults = ",".join(str(sitl_dir / p) for p in ("copter.parm", "fire_drone.parm") if (sitl_dir / p).exists())
    sitl_cmd = [str(sitl_dir / "ArduCopter.elf"), "--model", cfg["sitl"]["model"],
                "--home", f"{h['lat']},{h['lon']},{h['alt_amsl']},{h['heading']}",
                "--speedup", str(cfg["sitl"]["speedup"]), "--defaults", defaults, "-I0", "-w"]
    print("[run] starting ArduPilot SITL (ArduCopter) ...")
    procs.append(subprocess.Popen(sitl_cmd, cwd=sitl_dir, stdout=open(logs / "sitl.log", "w"),
                                  stderr=subprocess.STDOUT))
    time.sleep(1.5)

    print("[run] starting world simulator + 3D/VTX server ...")
    procs.append(subprocess.Popen([PY, "-m", "world.server"], cwd=ROOT, env=env))
    time.sleep(4)
    url = f"http://localhost:{cfg['links']['http_port']}/"
    if not a.no_browser:
        webbrowser.open(url)
        webbrowser.open(url + "mobile")

    if not a.no_brain:
        print(f"[run] brain (RPi5 companion) starts in {a.brain_delay:.0f}s ...")
        time.sleep(a.brain_delay)
        procs.append(subprocess.Popen([PY, "-m", "brain.main", "--sim"], cwd=ROOT, env=env))
    else:
        print("[run] SITL is waiting on tcp:127.0.0.1:5760 -> connect Mission Planner / QGC there")

    print("[run] running. Ctrl+C to stop everything.")
    try:
        while all(p.poll() is None for p in procs[:2]):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()
        print("[run] stopped")


if __name__ == "__main__":
    main()
