"""Wildfire spread + temperature model (the 'physical truth' of the simulated world).

Cellular automaton on a georeferenced grid with an elliptical, wind-driven spread rate
(Anderson / Rothermel-style length-to-breadth ellipse), heterogeneous fuel, fuel moisture,
flame-temperature life-cycle and post-burn cooling of the ash/smoulder zone.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from common.geo import LocalFrame

UNBURNED, BURNING, BURNED = 0, 1, 2


def _fbm(shape, rng, octaves=5, base=8):
    """Fractal value noise in [0,1]."""
    h, w = shape
    out = np.zeros(shape, np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        s = base * 2 ** o
        small = rng.random((max(2, h // s + 2), max(2, w // s + 2))).astype(np.float32)
        out += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.5
    out /= tot
    out -= out.min()
    return out / max(out.max(), 1e-6)


class FireModel:
    def __init__(self, cfg: dict, frame: LocalFrame, scene=None):
        fc = cfg["fire"]
        self.frame = frame
        self.cell = float(fc["cell_m"])
        self.n = int(fc["grid_size_m"] / self.cell)
        self.rng = np.random.default_rng(fc.get("seed", 1))
        ig = fc["ignition"]
        self.ign_e, self.ign_n = frame.to_enu(ig["lat"], ig["lon"])
        half = self.n * self.cell / 2
        self.e0, self.n0 = self.ign_e - half, self.ign_n - half  # SW corner of grid
        self.wind_speed = float(fc["wind_speed_ms"])
        self.wind_from = float(fc["wind_from_deg"])
        self.moisture = float(fc["fuel_moisture"])
        self.time_scale = float(fc.get("time_scale", 1.0))

        n = self.n
        # Fuel load: patchy grass/shrub/trees with some bare paths (no fuel)
        f = _fbm((n, n), self.rng, base=6)
        self.fuel = np.clip(0.5 + 0.75 * f, 0, 1.2).astype(np.float32)
        if scene is not None:
            # real land cover: trees/grass burn, roads/buildings don't (from satellite imagery + OSM)
            ee, nn = np.meshgrid(self.e0 + (np.arange(n) + 0.5) * self.cell, self.n0 + (np.arange(n) + 0.5) * self.cell)
            lc_fuel, _ = scene.fuel_and_cover(ee, nn)
            self.fuel = np.clip(lc_fuel * (0.75 + 0.5 * f), 0, 1.2).astype(np.float32)
        else:
            paths = _fbm((n, n), self.rng, octaves=3, base=24)
            self.fuel[np.abs(paths - 0.5) < 0.005] = 0.0  # footpaths act as small fuel breaks
        self.state = np.zeros((n, n), np.uint8)
        self.t_ign = np.full((n, n), np.inf, np.float32)
        self.burn_dur = (70 + 110 * self.fuel + 30 * self.rng.random((n, n))).astype(np.float32)
        self.peak_temp = (520 + 380 * np.clip(self.fuel, 0, 1) + 60 * self.rng.random((n, n))).astype(np.float32)
        self.smoulder = (self.rng.random((n, n)) < 0.04).astype(np.float32)
        self.temp = np.zeros((n, n), np.float32)
        self.t = 0.0  # fire time (s)

        c = n // 2
        self.state[c - 1:c + 2, c - 1:c + 2] = BURNING
        self.t_ign[c - 1:c + 2, c - 1:c + 2] = 0.0
        self.fuel[c - 2:c + 3, c - 2:c + 3] = np.maximum(self.fuel[c - 2:c + 3, c - 2:c + 3], 0.8)

        self._build_kernels()
        pre = float(fc.get("preburn_minutes", 0)) * 60
        while self.t < pre:
            self.step(2.0)
        self._wall_last = time.time()
        self.history = []  # (t, area_m2) truth samples

    # ------------------------------------------------------------------ physics
    def head_ros_ms(self):
        """Head-fire rate of spread (m/s)."""
        r0 = 0.6 / 60  # no-wind ROS, m/s (mixed grass/shrub)
        phi_w = 0.6 * self.wind_speed ** 1.4
        moist = max(0.05, 1 - 2.5 * self.moisture)
        return r0 * (1 + phi_w) * moist

    def _build_kernels(self):
        # wind blows TOWARDS (from + 180)
        to = math.radians((self.wind_from + 180) % 360)
        wx, wy = math.sin(to), math.cos(to)  # east, north
        u_kmh = self.wind_speed * 3.6
        lb = min(6.0, 0.936 * math.exp(0.0461 * u_kmh) + 0.461 * math.exp(-0.0692 * u_kmh) + 0.2)
        ecc = math.sqrt(max(0.0, 1 - 1 / lb ** 2))
        rh = self.head_ros_ms()
        self.kernels = []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                # neighbour at (row+di, col+dj) burns cell (row, col): spread dir is -offset
                de, dn = -dj, -di  # spread vector neighbour->cell; rows increase northwards (row 0 = south)
                dist = math.hypot(de, dn) * self.cell
                cos_t = (de * wx + dn * wy) / math.hypot(de, dn)
                ros = rh * (1 - ecc) / (1 - ecc * cos_t)
                self.kernels.append((di, dj, ros / dist))
        self.lb, self.ecc = lb, ecc

    def step(self, dt: float):
        st = self.state
        burning = (st == BURNING).astype(np.float32)
        # flame intensity factor of each burning cell (ramps up, then down)
        age = np.where(st == BURNING, self.t - self.t_ign, 0)
        inten = burning * np.clip(age / 15.0, 0.3, 1.0) * np.clip(self.fuel, 0.2, 1.2)
        rate = np.zeros_like(inten)
        pad = np.pad(inten, 1)
        n = self.n
        for di, dj, k in self.kernels:
            rate += k * pad[1 + di:1 + di + n, 1 + dj:1 + dj + n]
        p = 1 - np.exp(-rate * dt * np.clip(self.fuel, 0, 1.2) * self.rng.uniform(0.6, 1.4, rate.shape))
        ign = (st == UNBURNED) & (self.fuel > 0.05) & (self.rng.random(st.shape) < p)
        st[ign] = BURNING
        self.t_ign[ign] = self.t
        done = (st == BURNING) & (self.t - self.t_ign > self.burn_dur)
        st[done] = BURNED
        self.t += dt

    def update_temperature(self):
        age = self.t - self.t_ign
        temp = np.zeros_like(self.temp)
        b = self.state == BURNING
        rise = np.clip(age / 12.0, 0, 1)
        fall = np.clip(1 - (age - 0.6 * self.burn_dur) / (0.4 * self.burn_dur), 0.15, 1)
        temp[b] = (self.peak_temp * rise * fall)[b]
        d = self.state == BURNED
        since = (age - self.burn_dur)[d]
        temp[d] = 180 * np.exp(-since / 240.0) + self.smoulder[d] * 260 * np.exp(-since / 900.0)
        self.temp = temp  # excess over ambient (deg C)

    def advance_realtime(self):
        now = time.time()
        dt = (now - self._wall_last) * self.time_scale
        self._wall_last = now
        while dt > 0:
            h = min(dt, 2.0)
            self.step(h)
            dt -= h
        self.update_temperature()
        self.history.append((now, self.burned_area_m2(), self.front_distance()))
        self.history = self.history[-2000:]

    def front_distance(self):
        """Max downwind distance of the burned area from the ignition point (m)."""
        rows, cols = np.nonzero(self.state > 0)
        if len(rows) == 0:
            return 0.0
        e, n = self.grid_to_enu(rows, cols)
        to = math.radians((self.wind_from + 180) % 360)
        return float(np.max((e - self.ign_e) * math.sin(to) + (n - self.ign_n) * math.cos(to)))

    def measured_head_ros(self, window_s=240):
        h = [x for x in self.history if x[0] > self.history[-1][0] - window_s] if self.history else []
        if len(h) < 5 or h[-1][0] - h[0][0] < 30:
            return None
        t = np.array([x[0] for x in h]); d = np.array([x[2] for x in h])
        return float(np.polyfit(t - t[0], d, 1)[0] * 60)

    # ------------------------------------------------------------------ queries
    def grid_to_enu(self, rows, cols):
        return self.e0 + (np.asarray(cols) + 0.5) * self.cell, self.n0 + (np.asarray(rows) + 0.5) * self.cell

    def burned_area_m2(self):
        return float(np.count_nonzero(self.state > 0)) * self.cell ** 2

    def emitters(self, bin_m=12.0, max_n=60):
        """Coarse clusters of burning cells for the 3D renderer: [(lat, lon, intensity, size_m)]."""
        rows, cols = np.nonzero(self.state == BURNING)
        if len(rows) == 0:
            return []
        b = max(1, int(bin_m / self.cell))
        key = (rows // b) * 100000 + (cols // b)
        uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        tsum = np.bincount(inv, weights=self.temp[rows, cols])
        rsum = np.bincount(inv, weights=rows)
        csum = np.bincount(inv, weights=cols)
        order = np.argsort(-tsum)[:max_n]
        out = []
        for i in order:
            e, n = self.grid_to_enu(rsum[i] / cnt[i], csum[i] / cnt[i])
            lat, lon = self.frame.to_ll(e, n)
            inten = float(np.clip(tsum[i] / cnt[i] / 900.0, 0.1, 1.0)) * min(1.0, cnt[i] / (b * b) + 0.3)
            out.append([round(float(lat), 7), round(float(lon), 7), round(inten, 3),
                        round(float(math.sqrt(cnt[i]) * self.cell), 1)])
        return out

    def contours_ll(self, mask, simplify_m=2.0):
        m = mask.astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for c in cs:
            if cv2.contourArea(c) < 2:
                continue
            c = cv2.approxPolyDP(c, simplify_m / self.cell, True)[:, 0, :]
            e, n = self.grid_to_enu(c[:, 1], c[:, 0])
            lat, lon = self.frame.to_ll(e, n)
            polys.append([[round(float(a), 7), round(float(b), 7)] for a, b in zip(lat, lon)])
        return polys

    def burn_rgba(self) -> bytes:
        """RGBA8 grid for the 3D view's tree shader (row 0 = south): R burned/burning, G flaming."""
        a = np.zeros((self.n, self.n, 4), np.uint8)
        a[..., 0] = np.where(self.state > 0, 255, 0)
        a[..., 1] = np.clip(np.where(self.state == BURNING, self.temp / 900 * 255, 0), 0, 255).astype(np.uint8)
        a[..., 3] = 255
        return a.tobytes()

    def truth(self):
        burning = self.state == BURNING
        rows, cols = np.nonzero(self.state > 0)
        if len(rows):
            e, n = self.grid_to_enu(rows.mean(), cols.mean())
            clat, clon = self.frame.to_ll(e, n)
        else:
            clat, clon = self.frame.lat0, self.frame.lon0
        return {
            "fire_time_s": round(self.t, 1),
            "area_m2": self.burned_area_m2(),
            "active_front_cells": int(burning.sum()),
            "head_ros_m_per_min": round(self.measured_head_ros() or self.head_ros_ms() * 60 * self.time_scale, 2),
            "model_head_ros_m_per_min": round(self.head_ros_ms() * 60 * self.time_scale, 2),
            "spread_direction_deg": (self.wind_from + 180) % 360,
            "length_to_breadth": round(self.lb, 2),
            "centroid": [float(clat), float(clon)],
            "max_temp_c": float(self.temp.max() + 30),
            "wind_speed_ms": self.wind_speed, "wind_from_deg": self.wind_from,
            "time_scale": self.time_scale,
        }
