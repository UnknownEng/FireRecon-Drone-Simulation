"""Local terrain grid (ENU, metres above home) + ray/terrain intersection.

Used by the world (true thermal rendering) and by the brain (georeferencing thermal
pixels with a DEM pre-loaded on the Pi's SD card, like a real system would).
"""
from __future__ import annotations

import cv2
import numpy as np

from common.geo import LocalFrame


class TerrainGrid:
    def __init__(self, frame: LocalFrame, center_en=(0.0, 0.0), size_m=4000.0, res_m=4.0, elevation=None):
        self.res = res_m
        self.n = int(size_m / res_m)
        self.e0 = center_en[0] - size_m / 2
        self.n0 = center_en[1] - size_m / 2
        if elevation is None:
            self.u = np.zeros((self.n, self.n), np.float32)
        else:
            ee, nn = np.meshgrid(self.e0 + (np.arange(self.n) + 0.5) * res_m,
                                 self.n0 + (np.arange(self.n) + 0.5) * res_m)
            lat, lon = frame.to_ll(ee, nn)
            self.u = (np.asarray(elevation(lat, lon), np.float32) - frame.alt0).astype(np.float32)

    @classmethod
    def from_dem(cls, frame, center_en, size_m=4000.0, res_m=4.0):
        from common.geodata import Elevation
        e0, n0 = center_en[0] - size_m / 2 - 100, center_en[1] - size_m / 2 - 100
        s, w = frame.to_ll(e0, n0)
        n, e = frame.to_ll(e0 + size_m + 200, n0 + size_m + 200)
        return cls(frame, center_en, size_m, res_m, Elevation(float(s), float(w), float(n), float(e)))

    def height(self, e, n):
        x = ((np.asarray(e) - self.e0) / self.res - 0.5).astype(np.float32)
        y = ((np.asarray(n) - self.n0) / self.res - 0.5).astype(np.float32)
        shp = x.shape
        if x.ndim < 2:
            x, y = x.reshape(1, -1), y.reshape(1, -1)
        return cv2.remap(self.u, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(shp)

    def march(self, cam_enu, rays, max_range=2000.0, step=4.0):
        """Exact ray / terrain intersection by ray marching + bisection (robust for shallow, grazing rays where
        the fixed-point iteration below can land far too short). rays: (N, 3). Returns (e, n, u, valid, range)."""
        cam = np.asarray(cam_enu, float)
        rays = np.asarray(rays, float).reshape(-1, 3)
        ts = np.arange(0.0, max_range + step, step)
        pe = cam[0] + rays[:, None, 0] * ts
        pn = cam[1] + rays[:, None, 1] * ts
        pu = cam[2] + rays[:, None, 2] * ts
        below = pu <= self.height(pe, pn)
        hit = below.any(axis=1)
        k = np.where(hit, below.argmax(axis=1), len(ts) - 1)
        lo, hi = ts[np.maximum(k - 1, 0)], ts[k]
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            e = cam[0] + rays[:, 0] * mid
            n = cam[1] + rays[:, 1] * mid
            under = cam[2] + rays[:, 2] * mid <= self.height(e, n)
            hi, lo = np.where(under, mid, hi), np.where(under, lo, mid)
        t = 0.5 * (lo + hi)
        e, n = cam[0] + rays[:, 0] * t, cam[1] + rays[:, 1] * t
        return e, n, self.height(e, n), hit & (k > 0), t

    def intersect(self, cam_enu, rays, max_range=3000.0, iters=6):
        """Ray / terrain intersection by fixed-point iteration (fine for gentle terrain).
        Returns (e, n, u, valid, range)."""
        cam = np.asarray(cam_enu, float)
        dz = rays[..., 2]
        down = dz < -1e-3
        g = np.full(dz.shape, float(self.height(np.array([cam[0]]), np.array([cam[1]]))[0]), np.float64)
        t = np.zeros(dz.shape)
        for _ in range(iters):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(down, (cam[2] - g) / -dz, np.inf)
            t = np.clip(np.nan_to_num(t, posinf=max_range), 0, max_range)
            e = cam[0] + rays[..., 0] * t
            n = cam[1] + rays[..., 1] * t
            g = self.height(e, n).astype(np.float64)
        valid = down & (t < max_range) & (cam[2] > g)
        return e, n, g, valid, t
