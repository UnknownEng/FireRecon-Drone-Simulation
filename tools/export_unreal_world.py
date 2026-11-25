"""Export the real mission area for Unreal from free, key-less data (no Cesium ion token needed).

    .venv\\Scripts\\python.exe tools\\export_unreal_world.py [session]

Writes <session>/unreal_world/:
  terrain_near.glb   2.4 x 2.4 km around home + fire: AWS Terrain Tiles DEM, 4 m mesh, Esri z18 imagery (8k texture)
  terrain_far.glb    16 x 16 km horizon ring: 50 m mesh, Esri z15 imagery (4k texture)
  buildings.glb      OpenStreetMap footprints extruded on the DEM, roofs textured with the same imagery
  tree_<variant>.glb low-poly tree models (vertex colours)
  trees.json         tree instances [e, n, u, yaw_deg, scale, variant] on canopy pixels of the imagery
All positions are ENU metres relative to home (glTF axes: x = east, y = up, z = -north), which Unreal's
glTF import turns into the mission's Unreal frame (x = east, y = -north, z = up, centimetres).
"""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.geo import LocalFrame  # noqa: E402
from common.geodata import CACHE, Elevation, LandCover, Mosaic  # noqa: E402

NEAR = dict(e0=-700.0, n0=-1100.0, size=2400.0, res=4.0, tex=8192, zoom=18)
FAR = dict(e0=-7500.0, n0=-7800.0, size=16000.0, res=50.0, tex=4096, zoom=15, drop=1.5)
MAX_TREES = 10000


# ------------------------------------------------------------------ glb writer
class Glb:
    def __init__(self):
        self.blobs, self.views, self.accessors = [], [], []
        self.meshes, self.nodes, self.materials, self.textures, self.images = [], [], [], [], []
        self.off = 0

    def _view(self, data: bytes, target=None):
        pad = (-len(data)) % 4
        v = {"buffer": 0, "byteOffset": self.off, "byteLength": len(data)}
        if target:
            v["target"] = target
        self.views.append(v)
        self.blobs.append(data + b"\0" * pad)
        self.off += len(data) + pad
        return len(self.views) - 1

    def accessor(self, arr, comp, typ, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        acc = {"bufferView": self._view(arr.tobytes(), target), "componentType": comp,
               "count": int(arr.shape[0]), "type": typ}
        if minmax:
            acc["min"] = arr.min(0).tolist()
            acc["max"] = arr.max(0).tolist()
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def image_material(self, jpeg: bytes, name, rough=0.95):
        self.images.append({"bufferView": self._view(jpeg), "mimeType": "image/jpeg", "name": name})
        self.textures.append({"source": len(self.images) - 1})
        self.materials.append({"name": name, "doubleSided": True, "pbrMetallicRoughness": {
            "baseColorTexture": {"index": len(self.textures) - 1}, "metallicFactor": 0.0, "roughnessFactor": rough}})
        return len(self.materials) - 1

    def color_material(self, rgb, name, rough=0.9):
        self.materials.append({"name": name, "doubleSided": True, "pbrMetallicRoughness": {
            "baseColorFactor": [*rgb, 1.0], "metallicFactor": 0.0, "roughnessFactor": rough}})
        return len(self.materials) - 1

    def mesh(self, name, prims):
        """prims: list of dict(pos (N,3) ENU, nrm (N,3) ENU, uv (N,2)|None, col (N,4)|None, idx (M,), mat)."""
        out = []
        for p in prims:
            g = lambda a: np.column_stack([a[:, 0], a[:, 2], -a[:, 1]]).astype(np.float32)  # ENU -> glTF  # noqa: E731
            attrs = {"POSITION": self.accessor(g(p["pos"]), 5126, "VEC3", 34962, True),
                     "NORMAL": self.accessor(g(p["nrm"]), 5126, "VEC3", 34962)}
            if p.get("uv") is not None:
                attrs["TEXCOORD_0"] = self.accessor(p["uv"].astype(np.float32), 5126, "VEC2", 34962)
            if p.get("col") is not None:
                attrs["COLOR_0"] = self.accessor(p["col"].astype(np.float32), 5126, "VEC4", 34962)
            out.append({"attributes": attrs, "indices": self.accessor(p["idx"].astype(np.uint32), 5125, "SCALAR", 34963),
                        "material": p["mat"]})
        self.meshes.append({"name": name, "primitives": out})
        self.nodes.append({"mesh": len(self.meshes) - 1, "name": name})

    def bytes(self):
        binary = b"".join(self.blobs)
        g = {"asset": {"version": "2.0", "generator": "fire-drone-sim unreal world"}, "scene": 0,
             "scenes": [{"nodes": list(range(len(self.nodes)))}], "nodes": self.nodes, "meshes": self.meshes,
             "materials": self.materials, "accessors": self.accessors, "bufferViews": self.views,
             "buffers": [{"byteLength": len(binary)}]}
        if self.images:
            g.update(images=self.images, textures=self.textures,
                     samplers=[{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}])
            for t in g["textures"]:
                t["sampler"] = 0
        js = json.dumps(g).encode()
        js += b" " * ((-len(js)) % 4)
        return (struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(binary))
                + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(binary), 0x004E4942) + binary)


# ------------------------------------------------------------------ helpers
def bbox_ll(frame, e0, n0, size, pad=60.0):
    s, w = frame.to_ll(e0 - pad, n0 - pad)
    n, e = frame.to_ll(e0 + size + pad, n0 + size + pad)
    return float(s), float(w), float(n), float(e)


def ortho(frame, box, zoom, px):
    """Esri imagery resampled onto an ENU-aligned square (row 0 = north edge) -> JPEG bytes."""
    m = Mosaic("esri", zoom, *bbox_ll(frame, box["e0"], box["n0"], box["size"]))
    t = (np.arange(px) + 0.5) / px * box["size"]
    img = np.zeros((px, px, 3), np.uint8)
    for r0 in range(0, px, 1024):                       # row blocks keep memory low for 8k textures
        ee, nn = np.meshgrid(box["e0"] + t, box["n0"] + box["size"] - t[r0:r0 + 1024])
        lat, lon = frame.to_ll(ee, nn)
        img[r0:r0 + 1024] = m.sample(lat, lon, interp=cv2.INTER_CUBIC).reshape(-1, px, 3)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return jpg.tobytes(), img


def grid(frame, elev, box, alt0, drop=0.0, hole=None):
    n = int(round(box["size"] / box["res"])) + 1
    t = np.arange(n) * box["res"]
    ee, nn = np.meshgrid(box["e0"] + t, box["n0"] + t)               # [row = north index, col = east index]
    lat, lon = frame.to_ll(ee, nn)
    uu = np.asarray(elev(lat, lon), np.float64) - alt0 - drop
    gn, ge = np.gradient(uu, box["res"])
    nrm = np.dstack([-ge, -gn, np.ones_like(uu)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    uv = np.dstack([(ee - box["e0"]) / box["size"], 1.0 - (nn - box["n0"]) / box["size"]])
    i, j = np.mgrid[0:n - 1, 0:n - 1]
    a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1   # b = east of a, c = north of a
    tris = np.stack([np.stack([a, b, c], -1), np.stack([b, d, c], -1)], 2).reshape(-1, 3)
    if hole is not None:
        he0, hn0, he1, hn1 = hole
        cent_e = ee.ravel()[tris].mean(1)
        cent_n = nn.ravel()[tris].mean(1)
        tris = tris[~((cent_e > he0) & (cent_e < he1) & (cent_n > hn0) & (cent_n < hn1))]
    pos = np.column_stack([ee.ravel(), nn.ravel(), uu.ravel()])
    return dict(pos=pos, nrm=nrm.reshape(-1, 3), uv=uv.reshape(-1, 2), idx=tris.ravel()), uu


def ear_clip(pts):
    """Triangulate a simple polygon (N,2) -> list of index triples (CCW)."""
    pts = np.asarray(pts, float)
    idx = list(range(len(pts)))
    area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    if area < 0:
        idx.reverse()
    out, guard = [], 0
    while len(idx) > 3 and guard < 5000:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            p0, p1, p2 = pts[i0], pts[i1], pts[i2]
            cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
            if cross <= 1e-9:
                continue
            inside = False
            for q in idx:
                if q in (i0, i1, i2):
                    continue
                p = pts[q]
                d1 = (p1[0] - p0[0]) * (p[1] - p0[1]) - (p1[1] - p0[1]) * (p[0] - p0[0])
                d2 = (p2[0] - p1[0]) * (p[1] - p1[1]) - (p2[1] - p1[1]) * (p[0] - p1[0])
                d3 = (p0[0] - p2[0]) * (p[1] - p2[1]) - (p0[1] - p2[1]) * (p[0] - p2[0])
                if d1 >= 0 and d2 >= 0 and d3 >= 0:
                    inside = True
                    break
            if not inside:
                out.append((i0, i1, i2))
                idx.pop(k)
                break
        else:
            break
    if len(idx) == 3:
        out.append(tuple(idx))
    return out


def buildings(frame, near, near_h, alt0):
    seen, blds = set(), []
    for f in sorted(CACHE.glob("osm_buildings_*.json")):
        for b in json.loads(f.read_text()):
            k = tuple(b["pts"][0])
            if k not in seen:
                seen.add(k)
                blds.append(b)
    res, n = near["res"], near_h.shape[0]

    def h_at(e, nn):
        x = np.clip((np.asarray(e) - near["e0"]) / res, 0, n - 1.001)
        y = np.clip((np.asarray(nn) - near["n0"]) / res, 0, n - 1.001)
        x0, y0 = x.astype(int), y.astype(int)
        fx, fy = x - x0, y - y0
        return (near_h[y0, x0] * (1 - fx) * (1 - fy) + near_h[y0, x0 + 1] * fx * (1 - fy)
                + near_h[y0 + 1, x0] * (1 - fx) * fy + near_h[y0 + 1, x0 + 1] * fx * fy)

    roof = dict(pos=[], nrm=[], uv=[], idx=[])
    wall = dict(pos=[], nrm=[], idx=[])
    kept = 0
    for b in blds:
        ll = np.array(b["pts"], float)
        if len(ll) > 2 and np.allclose(ll[0], ll[-1]):
            ll = ll[:-1]
        if len(ll) < 3:
            continue
        e, nn = frame.to_enu(ll[:, 0], ll[:, 1])
        e, nn = np.asarray(e, float), np.asarray(nn, float)
        if (e.min() < near["e0"] + 20 or e.max() > near["e0"] + near["size"] - 20 or
                nn.min() < near["n0"] + 20 or nn.max() > near["n0"] + near["size"] - 20):
            continue
        g = h_at(e, nn)
        base, top = g.min() - 0.5, g.max() + b["h"]
        tri = ear_clip(np.column_stack([e, nn]))
        if not tri:
            continue
        kept += 1
        o = len(roof["pos"])
        for x, y in zip(e, nn):
            roof["pos"].append((x, y, top))
            roof["nrm"].append((0, 0, 1))
            roof["uv"].append(((x - near["e0"]) / near["size"], 1 - (y - near["n0"]) / near["size"]))
        roof["idx"] += [o + i for t in tri for i in t]
        ccw = 0.5 * np.sum(e * np.roll(nn, -1) - np.roll(e, -1) * nn) > 0
        for k in range(len(e)):
            k2 = (k + 1) % len(e)
            dx, dy = e[k2] - e[k], nn[k2] - nn[k]
            L = math.hypot(dx, dy)
            if L < 1e-3:
                continue
            nx, ny = (dy / L, -dx / L) if ccw else (-dy / L, dx / L)   # outward normal
            o = len(wall["pos"])
            for x, y, z in ((e[k], nn[k], base), (e[k2], nn[k2], base), (e[k2], nn[k2], top), (e[k], nn[k], top)):
                wall["pos"].append((x, y, z))
                wall["nrm"].append((nx, ny, 0))
            # front face = outward: CCW seen from outside
            wall["idx"] += ([o, o + 1, o + 2, o, o + 2, o + 3] if ccw else [o, o + 2, o + 1, o, o + 3, o + 2])
    print(f"[world] buildings: {kept} of {len(blds)} inside the near area")
    return {k: np.array(v) for k, v in roof.items()}, {k: np.array(v) for k, v in wall.items()}, kept


def tree_models():
    from world.tree_glb import broadleaf, pine
    rng = np.random.default_rng(5)
    variants = {"broadleaf_a": broadleaf(rng, (0.20, 0.33, 0.13)), "broadleaf_b": broadleaf(rng, (0.27, 0.36, 0.15)),
                "pine": pine(rng, (0.13, 0.25, 0.12))}
    enu = lambda a: np.column_stack([a[:, 0], -a[:, 2], a[:, 1]])  # noqa: E731  builder is Y-up (x, up, z) -> ENU
    # (x, up, z) -> ENU -> glTF is a proper rotation, so the builder's triangle winding stays valid
    return {k: (enu(np.array(mb.P, float)), enu(np.array(mb.N, float)), np.array(mb.C, float), np.array(mb.I))
            for k, mb in variants.items()}


def crown_colors(trees, img, box, radius_m=1.8):
    """Linear RGB crown colour per tree, averaged from the orthophoto under it (matches the real canopy)."""
    px = img.shape[0]
    k = max(1, int(round(radius_m / box["size"] * px)))
    blur = cv2.blur(img, (2 * k + 1, 2 * k + 1)).astype(np.float32) / 255.0
    out = []
    for e, n, *_ in trees:
        x = int(np.clip((e - box["e0"]) / box["size"] * px, 0, px - 1))
        y = int(np.clip((box["n0"] + box["size"] - n) / box["size"] * px, 0, px - 1))
        b, g, r = blur[y, x]
        lin = np.array([r, g, b]) ** 2.2                      # sRGB photo -> linear vertex colour
        # the photo already contains the crowns' own shadows: lift a little so the 3D shading isn't doubled
        out.append(np.clip(lin * 1.35, 0.005, 0.6))
    return out


def write_tree_chunks(out: Path, trees, models, chunk_m=600.0, crowns=None):
    """Merge tree instances into a few static meshes (one per chunk_m square): simple and fast to import.
    crowns: optional per-tree linear RGB that replaces the leaf colour (keeps the model's per-vertex shading)."""
    for old in out.glob("trees_*.glb"):
        old.unlink()
    keys = {}
    for ti, t in enumerate(trees):
        keys.setdefault((math.floor(t[0] / chunk_m), math.floor(t[1] / chunk_m)), []).append((ti, t))
    for ci, (k, ts) in enumerate(sorted(keys.items())):
        pos, nrm, col, idx, base = [], [], [], [], 0
        for ti, (e, n, u, yaw, s, var) in ts:
            P, Nn, C, I = models[var]
            a = math.radians(yaw)
            R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            pos.append(P @ R.T * s + (e, n, u))
            nrm.append(Nn @ R.T)
            if crowns is not None:
                leaf = C[:, 1] > C[:, 0] * 1.15                          # green-dominant vertices = crown
                shade = C[:, 1] / max(1e-6, C[leaf, 1].mean()) if leaf.any() else np.ones(len(C))
                C = C.copy()
                C[leaf, :3] = np.clip(crowns[ti][None, :] * shade[leaf, None], 0, 1)
            col.append(C)
            idx.append(I + base)
            base += len(P)
        g = Glb()
        mat = g.color_material((1, 1, 1), "TreeVertexColor", 0.95)
        g.mesh(f"trees_{ci:02d}", [dict(pos=np.vstack(pos), nrm=np.vstack(nrm), col=np.vstack(col),
                                        idx=np.concatenate(idx), mat=mat)])
        (out / f"trees_{ci:02d}.glb").write_bytes(g.bytes())
    return len(keys)


def main(session=None, trees_only=False):
    sess = Path(session) if session else sorted(p for p in (ROOT / "recordings").glob("2*")
                                                if (p / "unreal_mission.json").exists())[-1]
    cfg = json.loads((sess / "world_config.json").read_text())
    home = cfg["home"]
    alt0 = float(cfg.get("ground_home", home["alt_amsl"]))
    frame = LocalFrame(home["lat"], home["lon"], alt0)
    out = sess / "unreal_world"
    out.mkdir(exist_ok=True)

    print("[world] near terrain: DEM + Esri z18 imagery ...")
    elev = Elevation(*bbox_ll(frame, NEAR["e0"], NEAR["n0"], NEAR["size"], 200), z=15)
    jpg, near_img = ortho(frame, NEAR, NEAR["zoom"], NEAR["tex"])
    g = Glb()
    mat = g.image_material(jpg, "TerrainNear")
    prim, near_h = grid(frame, elev, NEAR, alt0)
    g.mesh("terrain_near", [dict(prim, mat=mat)])
    if not trees_only:  # (re-writing an unchanged .glb would make Unreal re-import it)
        (out / "terrain_near.glb").write_bytes(g.bytes())
    print(f"[world]   {near_h.size} vertices, ground {near_h.min():.0f}..{near_h.max():.0f} m rel. home")
    nb = json.loads((out / "world.json").read_text()).get("buildings", 0) if trees_only else 0

    print("[world] far terrain: DEM + Esri z15 imagery ..." if not trees_only else "[world] (terrain + buildings kept)")
    if not trees_only:
        nb = export_far_and_buildings(frame, out, alt0, jpg, near_h)
    print("[world] trees on imagery canopy ...")
    trees, variants = export_trees(sess, frame, out, alt0, near_h, near_img)
    (out / "world.json").write_text(json.dumps({"near": NEAR, "far": FAR, "alt0": alt0, "buildings": nb,
                                                "trees": len(trees), "variants": variants}, indent=1))
    print("[world] done ->", out)
    return out


def export_far_and_buildings(frame, out, alt0, jpg, near_h):
    elev_far = Elevation(*bbox_ll(frame, FAR["e0"], FAR["n0"], FAR["size"], 400), z=12)
    jpg_far, _ = ortho(frame, FAR, FAR["zoom"], FAR["tex"])
    g = Glb()
    mat = g.image_material(jpg_far, "TerrainFar")
    hole = (NEAR["e0"] + 60, NEAR["n0"] + 60, NEAR["e0"] + NEAR["size"] - 60, NEAR["n0"] + NEAR["size"] - 60)
    prim, _ = grid(frame, elev_far, FAR, alt0, drop=FAR["drop"], hole=hole)
    g.mesh("terrain_far", [dict(prim, mat=mat)])
    (out / "terrain_far.glb").write_bytes(g.bytes())

    print("[world] buildings (OpenStreetMap) ...")
    roof, wall, nb = buildings(frame, NEAR, near_h, alt0)
    if nb:
        g = Glb()
        rmat = g.image_material(jpg, "Roofs", 0.8)
        wmat = g.color_material((0.62, 0.59, 0.55), "Walls", 0.85)
        g.mesh("buildings", [dict(roof, mat=rmat), dict(wall, uv=None, mat=wmat)])
        (out / "buildings.glb").write_bytes(g.bytes())
    return nb


def export_trees(sess, frame, out, alt0, near_h, near_img):
    models = tree_models()
    variants = list(models)
    lc = LandCover(*bbox_ll(frame, NEAR["e0"], NEAR["n0"], NEAR["size"], 0), z=17)
    # keep the trees nearest the middle of the flight (home <-> fire), where the cameras spend their time
    mission = json.loads((sess / "unreal_mission.json").read_text())
    fe, fn = mission["fire_centroid_en"]
    mlat, mlon = frame.to_ll(fe * 0.6, fn * 0.6)
    lat, lon = lc.tree_points(LocalFrame(float(mlat), float(mlon), alt0), max_n=MAX_TREES)
    e, nn = frame.to_enu(lat, lon)
    rng = np.random.default_rng(9)
    x = np.clip((e - NEAR["e0"]) / NEAR["res"], 0, near_h.shape[1] - 1).astype(int)
    y = np.clip((nn - NEAR["n0"]) / NEAR["res"], 0, near_h.shape[0] - 1).astype(int)
    trees = [[round(float(a), 2), round(float(b), 2), round(float(near_h[yy, xx]) - 0.3, 2),
              round(float(rng.uniform(0, 360)), 1), round(float(rng.uniform(0.75, 1.3)), 2),
              variants[int(rng.choice(3, p=[0.42, 0.33, 0.25]))]] for a, b, xx, yy in zip(e, nn, x, y)]
    (out / "trees.json").write_text(json.dumps(trees))
    for old in out.glob("tree_*.glb"):
        old.unlink()
    crowns = crown_colors(trees, near_img, NEAR)
    print(f"[world] {len(trees)} trees in {write_tree_chunks(out, trees, models, crowns=crowns)} meshes"
          " (crowns coloured from the imagery)")
    return trees, variants


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else None, trees_only="--trees-only" in sys.argv)
