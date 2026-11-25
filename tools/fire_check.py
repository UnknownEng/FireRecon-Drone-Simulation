"""Run the fire model alone (no drone) and print how it grows. Useful to calibrate a scenario.

    python tools/fire_check.py [minutes] [--flat]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.geo import LocalFrame  # noqa: E402
from common.geodata import resolve_home  # noqa: E402
from world.fire_model import BURNING, FireModel  # noqa: E402


def main():
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else 20
    cfg = json.loads((ROOT / "config.json").read_text())
    home = resolve_home(cfg)
    frame = LocalFrame(home["lat"], home["lon"], home["alt_amsl"])
    scene = None
    if "--flat" not in sys.argv:
        from world.scene import Scene
        scene = Scene(cfg, frame)
    t0 = time.time()
    f = FireModel(cfg, frame, scene)
    print(f"pre-burn {cfg['fire']['preburn_minutes']} min done in {time.time() - t0:.1f}s, "
          f"area {f.burned_area_m2():.0f} m2, fuels {sorted(f.behaviour)}")
    for m, fb in f.behaviour.items():
        print(f"  FM{m}: {(f.model == m).mean() * 100:4.1f}% of grid  R0 {fb.r0_m_s * 60:.2f} m/min")
    wall = 0.0
    while wall < minutes * 60:
        f.advance(10.0, now=wall)
        wall += 10.0
        if int(wall) % 60 == 0:
            tr = f.truth()
            print(f"t+{wall / 60:4.1f} min  area {tr['area_m2']:8.0f} m2  head ROS {tr['head_ros_m_per_min']:6.2f} m/min "
                  f"dir {tr['spread_direction_deg']:5.0f}  back {tr['back_ros_m_per_min']}  I {tr['byram_intensity_kw_m']:6.0f} kW/m"
                  f"  flaming {int((f.state == BURNING).sum())} cells  wind {tr['wind_now']}")
    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
