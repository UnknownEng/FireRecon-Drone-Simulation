"""Writes unreal/assets/flame_bunch.glb: five crossed vertical quads (~1 x 1 m, varied angle / size) (base at z=0) used as flame
cards along the burning front in the Unreal render (the material makes them flicker and glow)."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.export_unreal_world import Glb  # noqa: E402


def main():
    pos, nrm, uv, idx = [], [], [], []
    rng = np.random.default_rng(5)
    for k in range(5):
        a = math.radians(k * 36.0 + rng.uniform(-10, 10))
        sw, sh = rng.uniform(0.7, 1.0), rng.uniform(0.75, 1.0)
        off = rng.uniform(-0.15, 0.15, 2)
        d = np.array([math.cos(a), math.sin(a), 0.0])       # quad width direction (ENU)
        nv = np.array([-math.sin(a), math.cos(a), 0.0])
        base = len(pos)
        for (s, h) in ((-0.5, 0.0), (0.5, 0.0), (0.5, 1.0), (-0.5, 1.0)):
            pos.append(d * s * sw + np.array([off[0], off[1], h * sh]))
            nrm.append(nv)
            uv.append((s + 0.5, 1.0 - h))
        idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    g = Glb()
    mat = g.color_material((1.0, 0.5, 0.1), "flame")
    g.mesh("flame_bunch", [dict(pos=np.array(pos), nrm=np.array(nrm), uv=np.array(uv), col=None,
                                idx=np.array(idx), mat=mat)])
    out = ROOT / "unreal" / "assets" / "flame_bunch.glb"
    out.write_bytes(g.bytes())
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
