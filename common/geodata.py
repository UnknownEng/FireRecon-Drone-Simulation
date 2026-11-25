"""Free, key-less real-world data for the simulated world.

* Elevation:  AWS Terrain Tiles (Terrarium PNG, public dataset, no key)
* Imagery:    Esri World Imagery tiles -> land-cover (tree canopy / grass / paved / bare)
* Buildings:  OpenStreetMap via the Overpass API
Everything is downloaded once and cached under data/.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data"
UA = {"User-Agent": "fire-drone-sim/1.0 (educational simulator)"}

TERRAIN_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
ESRI_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]


# ------------------------------------------------------------------ web-mercator tile math
def ll_to_px(lat, lon, z):
    """Global pixel coords (256-px tiles) at zoom z."""
    n = 256 * 2 ** z
    x = (np.asarray(lon) + 180.0) / 360.0 * n
    s = np.sin(np.radians(np.asarray(lat)))
    y = (0.5 - np.log((1 + s) / (1 - s)) / (4 * np.pi)) * n
    return x, y


def px_to_ll(x, y, z):
    n = 256 * 2 ** z
    lon = np.asarray(x) / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * np.asarray(y) / n))))
    return lat, lon


def fetch(url, path: Path, retries=3):
    if path.exists() and path.stat().st_size > 0:
        return path.read_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
                data = r.read()
            path.write_bytes(data)
            return data
        except Exception as e:
            if i == retries - 1:
                raise RuntimeError(f"download failed {url}: {e}")
            time.sleep(1 + i)


def terrain_tile(z, x, y) -> bytes:
    return fetch(TERRAIN_URL.format(z=z, x=x, y=y), CACHE / "terrain" / str(z) / str(x) / f"{y}.png")


class Mosaic:
    """Stitched raster of web-mercator tiles over a lat/lon box."""

    def __init__(self, kind, z, south, west, north, east):
        self.z = z
        x0, y1 = ll_to_px(south, west, z)
        x1, y0 = ll_to_px(north, east, z)
        self.tx0, self.ty0 = int(x0 // 256), int(y0 // 256)
        tx1, ty1 = int(x1 // 256), int(y1 // 256)
        def get(tx, ty):
            if kind == "terrain":
                return terrain_tile(z, tx, ty)
            return fetch(ESRI_URL.format(z=z, x=tx, y=ty), CACHE / "esri" / str(z) / str(tx) / f"{ty}.jpg")

        keys = [(tx, ty) for ty in range(self.ty0, ty1 + 1) for tx in range(self.tx0, tx1 + 1)]
        with ThreadPoolExecutor(8) as ex:
            tiles = dict(zip(keys, ex.map(lambda k: get(*k), keys)))
        rows = []
        for ty in range(self.ty0, ty1 + 1):
            row = []
            for tx in range(self.tx0, tx1 + 1):
                data = tiles[(tx, ty)]
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    img = np.zeros((256, 256, 3), np.uint8)
                row.append(img)
            rows.append(np.hstack(row))
        self.img = np.vstack(rows)  # BGR

    def sample(self, lat, lon, arr=None, interp=cv2.INTER_LINEAR):
        arr = self.img if arr is None else arr
        x, y = ll_to_px(lat, lon, self.z)
        mx = (np.asarray(x, np.float64) - self.tx0 * 256 - 0.5).astype(np.float32)
        my = (np.asarray(y, np.float64) - self.ty0 * 256 - 0.5).astype(np.float32)
        if mx.ndim == 0:
            mx, my = mx.reshape(1, 1), my.reshape(1, 1)
        elif mx.ndim == 1:
            mx, my = mx.reshape(1, -1), my.reshape(1, -1)
        return cv2.remap(arr, mx, my, interp, borderMode=cv2.BORDER_REPLICATE)


class Elevation:
    def __init__(self, south, west, north, east, z=15):
        m = Mosaic("terrain", z, south, west, north, east)
        b, g, r = [m.img[..., i].astype(np.float32) for i in range(3)]
        self.h = (r * 256 + g + b / 256 - 32768).astype(np.float32)
        self.h = cv2.GaussianBlur(self.h, (0, 0), 0.8)
        self.m = m

    def __call__(self, lat, lon):
        out = self.m.sample(lat, lon, self.h)
        return out.reshape(np.shape(lat)) if np.ndim(lat) else float(out[0, 0])


class LandCover:
    """Classifies satellite imagery into canopy / grass / paved / bare (simple colour rules)."""

    def __init__(self, south, west, north, east, z=17):
        self.m = Mosaic("esri", z, south, west, north, east)
        bgr = self.m.img.astype(np.float32)
        b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
        bright = (r + g + b) / 3
        exg = (2 * g - r - b) / np.maximum(r + g + b, 1)     # excess-green vegetation index
        hsv = cv2.cvtColor(self.m.img, cv2.COLOR_BGR2HSV).astype(np.float32)
        sat = hsv[..., 1] / 255
        veg = np.clip((exg - 0.02) / 0.12, 0, 1)
        canopy = ((veg > 0.35) & (bright < 95)).astype(np.float32)       # dark green = tree crowns
        canopy = cv2.morphologyEx(canopy, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        grass = np.clip(veg - canopy, 0, 1)
        paved = ((sat < 0.16) & (bright > 95) & (veg < 0.1)).astype(np.float32)
        dry = ((hsv[..., 0] > 10) & (hsv[..., 0] < 30) & (sat > 0.18) & (veg < 0.35)).astype(np.float32)  # dry grass / soil
        self.layers = {"veg": veg.astype(np.float32), "canopy": canopy, "grass": grass.astype(np.float32),
                       "paved": paved, "dry": dry}

    def sample(self, name, lat, lon):
        out = self.m.sample(lat, lon, self.layers[name])
        return out.reshape(np.shape(lat))

    def tree_points(self, frame, max_n=9000, spacing_m=5.5, seed=4):
        """Tree positions (lat, lon) placed on dark-green canopy pixels."""
        can = self.layers["canopy"]
        m_per_px = 156543.03 * math.cos(math.radians(frame.lat0)) / 2 ** self.m.z
        step = max(1, int(round(spacing_m / m_per_px)))
        dens = cv2.blur(can, (step, step))
        rng = np.random.default_rng(seed)
        ys, xs = np.mgrid[step // 2:can.shape[0]:step, step // 2:can.shape[1]:step]
        jx = xs + rng.uniform(-step / 2, step / 2, xs.shape)
        jy = ys + rng.uniform(-step / 2, step / 2, ys.shape)
        d = dens[np.clip(jy.astype(int), 0, can.shape[0] - 1), np.clip(jx.astype(int), 0, can.shape[1] - 1)]
        keep = d > rng.uniform(0.35, 0.75, d.shape)
        px = jx[keep] + self.m.tx0 * 256
        py = jy[keep] + self.m.ty0 * 256
        lat, lon = px_to_ll(px, py, self.m.z)
        if len(lat) > max_n:
            # keep the trees nearest the area of interest (frame origin is the area centre)
            e, n = frame.to_enu(lat, lon)
            idx = np.argsort(np.hypot(e, n))[:max_n]
            lat, lon = lat[idx], lon[idx]
        return lat, lon


def osm_buildings(south, west, north, east):
    key = hashlib.md5(f"{south:.4f}{west:.4f}{north:.4f}{east:.4f}".encode()).hexdigest()[:10]
    path = CACHE / f"osm_buildings_{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    q = f'[out:json][timeout:60];(way["building"]({south},{west},{north},{east}););out geom tags;'
    data = None
    for url in OVERPASS:
        try:
            req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": q}).encode(), headers=UA)
            with urllib.request.urlopen(req, timeout=90) as r:
                data = json.loads(r.read())
            break
        except Exception as e:
            print(f"[geo] overpass {url} failed: {e}")
    out = []
    rng = np.random.default_rng(11)
    for el in (data or {}).get("elements", []):
        g = el.get("geometry")
        if not g or len(g) < 4:
            continue
        t = el.get("tags", {})
        h = None
        try:
            if "height" in t:
                h = float(str(t["height"]).split()[0])
            elif "building:levels" in t:
                h = float(t["building:levels"]) * 3.2 + 1.0
        except ValueError:
            pass
        if h is None:
            h = float(rng.choice([3.5, 6.8, 7.2, 7.5, 10.4], p=[.15, .3, .3, .15, .1]))
        out.append({"pts": [[round(p["lat"], 7), round(p["lon"], 7)] for p in g], "h": round(h, 1)})
    path.parent.mkdir(parents=True, exist_ok=True)
    if data is not None:
        path.write_text(json.dumps(out))
    return out


def resolve_home(cfg: dict) -> dict:
    """Home with alt_amsl taken from the DEM when config says "auto"."""
    h = dict(cfg["home"])
    if h.get("alt_amsl") in (None, "auto"):
        d = 0.003
        el = Elevation(h["lat"] - d, h["lon"] - d, h["lat"] + d, h["lon"] + d)
        h["alt_amsl"] = round(float(el(h["lat"], h["lon"])), 1)
    return h
