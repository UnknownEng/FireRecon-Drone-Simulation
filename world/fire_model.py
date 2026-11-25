"""Wildfire spread + temperature model (the 'physical truth' of the simulated world).

Spread physics (what fire-behaviour software such as BehavePlus / FARSITE uses):
  * Rothermel (1972) surface rate of spread per cell from a standard Anderson fuel model chosen from the
    real land cover (grass, dry grass, pine litter, timber understory; roads/buildings don't burn),
    fuel moisture, midflame wind (wind adjustment factor by cover) and the real terrain slope (DEM).
  * Wind and slope combined as vectors -> head direction + effective wind -> Anderson (1983) ellipse.
  * Gusty wind: direction and speed wander smoothly over time.
  * Minimum-travel-time spread on a 16-neighbour grid: every cell gets an exact arrival (ignition) time.
Thermal life-cycle per cell: flaming (flame residence time + front crossing time, temperature from
Byram intensity) -> smouldering of heavy fuel -> cooling ash, which stays warmer than the surroundings
in the sun (black, dry surface).
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from common.geo import LocalFrame
from world.rothermel import ellipse_ros, fuel_behaviour, length_to_breadth

UNBURNED, BURNING, BURNED = 0, 1, 2

# land-cover class -> (Anderson fuel model, wind adjustment factor 20 ft -> midflame)
COVER_FUEL = {
    "grass": (1, 0.40),
    "dry": (3, 0.44),
    "mixed": (2, 0.30),
    "open_forest": (2, 0.30),   # open pine stand with grass understory
    "canopy": (9, 0.20),        # long-needle pine litter under closed canopy
    "shrub": (5, 0.40),
}

# 16-neighbour stencil (rows go north): (d_row, d_col)
_OFFS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)] + \
        [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]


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


def _shift(a, dr, dc, fill):
    """out[r, c] = a[r + dr, c + dc] (fill outside)."""
    n, m = a.shape
    out = np.full_like(a, fill)
    rs, re_ = max(0, -dr), min(n, n - dr)
    cs, ce = max(0, -dc), min(m, m - dc)
    out[rs:re_, cs:ce] = a[rs + dr:re_ + dr, cs + dc:ce + dc]
    return out


class FireModel:
    def __init__(self, cfg: dict, frame: LocalFrame, scene=None):
        fc = cfg["fire"]
        self.frame = frame
        self.cell = float(fc["cell_m"])
        self.n = int(fc["grid_size_m"] / self.cell)
        self.rng = np.random.default_rng(fc.get("seed", 1))
        ig = fc["ignition"]
        self.ign_e, self.ign_n = (float(v) for v in frame.to_enu(ig["lat"], ig["lon"]))
        half = self.n * self.cell / 2
        self.e0, self.n0 = self.ign_e - half, self.ign_n - half  # SW corner of grid
        self.wind_speed = float(fc["wind_speed_ms"])
        self.wind_from = float(fc["wind_from_deg"])
        self.moisture = float(fc["fuel_moisture"])
        self.time_scale = float(fc.get("time_scale", 1.0))
        self.gust = float(fc.get("wind_variability", 0.25))     # relative speed / direction (x 40 deg) wander
        n = self.n
        ee, nn = np.meshgrid(self.e0 + (np.arange(n) + 0.5) * self.cell, self.n0 + (np.arange(n) + 0.5) * self.cell)

        # ---- fuels from land cover
        noise = _fbm((n, n), self.rng, base=6)
        model = np.zeros((n, n), np.int16)
        waf = np.full((n, n), 0.4, np.float32)
        if scene is not None:
            fuel01, cov = scene.fuel_and_cover(ee, nn)
            burnable = fuel01 > 0.05
            canopy, grass, dry = cov["canopy"], cov["grass"], cov["dry"]
            # imagery can't tell open from closed stands: patches of each inside the forest
            stand = _fbm((n, n), self.rng, octaves=4, base=10)
            cls = np.select([(canopy > 0.55) & (stand > 0.58), canopy > 0.55,
                             (canopy > 0.2) & (grass + dry > 0.2), dry > 0.45],
                            ["canopy", "open_forest", "mixed", "dry"], "grass")
            self.terrain = scene.terrain
        else:
            burnable = np.ones((n, n), bool)
            paths = _fbm((n, n), self.rng, octaves=3, base=24)
            burnable[np.abs(paths - 0.5) < 0.006] = False
            cls = np.where(noise > 0.62, "canopy", np.where(noise > 0.45, "mixed", "grass"))
            self.terrain = None
        for name, (fm, w) in COVER_FUEL.items():
            sel = (cls == name) & burnable
            model[sel] = fm
            waf[sel] = w
        self.model = model
        self.waf = waf
        self.burnable = model > 0
        self.fuel_var = (0.8 + 0.4 * noise).astype(np.float32)     # +-20 % local variation of fuel load
        self.behaviour = {m: fuel_behaviour(m, self.moisture) for m in np.unique(model[model > 0]).tolist()}
        # legacy 0..1.2 'fuel' used by renderers
        self.fuel = np.where(self.burnable, np.clip(0.4 + 0.8 * (model == 9) + 0.6 * (model == 2) +
                                                    0.2 * (model == 3), 0, 1.2) * self.fuel_var, 0).astype(np.float32)

        # ---- slope from the DEM (upslope unit vector, tan slope)
        if self.terrain is not None:
            h = self.terrain.height(ee, nn).astype(np.float32)
            gy, gx = np.gradient(cv2.GaussianBlur(h, (0, 0), 1.5), self.cell)   # d/dnorth, d/deast
            self.tan_slope = np.hypot(gx, gy).astype(np.float32)
            self.upslope = np.arctan2(gx, gy).astype(np.float32)            # bearing (rad, from north)
        else:
            self.tan_slope = np.zeros((n, n), np.float32)
            self.upslope = np.zeros((n, n), np.float32)

        # ---- static per-cell Rothermel terms
        self.r0 = np.zeros((n, n), np.float32)
        self.ir = np.zeros((n, n), np.float32)
        self.tau = np.full((n, n), 10.0, np.float32)
        self.heavy = np.zeros((n, n), np.float32)
        self.phi_s = np.zeros((n, n), np.float32)
        for m, fb in self.behaviour.items():
            sel = model == m
            self.r0[sel] = fb.r0_m_s * self.fuel_var[sel]
            self.ir[sel] = fb.ir_kw_m2 * self.fuel_var[sel]
            self.tau[sel] = fb.tau_s
            self.heavy[sel] = fb.heavy_load_kg_m2
            self.phi_s[sel] = fb.phi_s(self.tan_slope[sel])

        self.state = np.zeros((n, n), np.uint8)
        self.t_ign = np.full((n, n), np.inf, np.float64)
        self.flame_dur = np.full((n, n), 30.0, np.float32)
        self.byram = np.zeros((n, n), np.float32)
        self.smoulder_hot = (self.rng.random((n, n)) < 0.05).astype(np.float32)
        self.temp = np.zeros((n, n), np.float32)
        self.smoke = np.zeros((n, n), np.float32)
        self.t = 0.0  # fire time (s)
        self._wind_t = -1e9
        self._wind_phase = self.rng.uniform(0, 100, 4)
        self.wind_now = (self.wind_speed, self.wind_from)

        c = n // 2
        ign = np.zeros((n, n), bool)
        ign[c - 1:c + 2, c - 1:c + 2] = True
        if not self.burnable[ign].any():       # ignition point on a road: move to nearest fuel
            rr, cc = np.nonzero(self.burnable)
            k = int(np.argmin((rr - c) ** 2 + (cc - c) ** 2))
            ign[:] = False
            ign[rr[k], cc[k]] = True
        self.state[ign & self.burnable] = BURNING
        self.t_ign[ign & self.burnable] = 0.0
        self._update_wind(force=True)

        self.history = []        # (t_wall, area_m2, per-bearing max distance from ignition [36])
        pre = float(fc.get("preburn_minutes", 0)) * 60
        while self.t < pre:
            self.step(min(5.0, pre - self.t + 1e-6))
        self._wall_last = time.time()

    # ------------------------------------------------------------------ physics
    def _update_wind(self, force=False):
        """Gusty wind: smooth random wander of speed (+-gust) and direction (+-gust*40 deg)."""
        if not force and self.t - self._wind_t < 15.0:
            return
        self._wind_t = self.t
        p, t = self._wind_phase, self.t
        wob = lambda a, b: math.sin(t / (90 + 40 * a) + b) * 0.6 + math.sin(t / (37 + 11 * a) + 2 * b) * 0.4
        spd = self.wind_speed * (1 + self.gust * wob(p[0], p[1]))
        dfrom = self.wind_from + self.gust * 40.0 * wob(p[2], p[3])
        self.wind_now = (max(0.0, spd), dfrom % 360)
        self._build_spread(*self.wind_now)

    def _build_spread(self, wind_ms, wind_from):
        """Per-cell head ROS / direction / eccentricity -> inverse ROS for the 16 stencil directions."""
        to = math.radians((wind_from + 180) % 360)
        mid = wind_ms * self.waf
        phi_w = np.zeros_like(self.r0)
        for m, fb in self.behaviour.items():
            sel = self.model == m
            phi_w[sel] = fb.phi_w(mid[sel])
        # vector sum of wind and slope effects (Rothermel 1972 / FARSITE)
        vx = phi_w * math.sin(to) + self.phi_s * np.sin(self.upslope)
        vy = phi_w * math.cos(to) + self.phi_s * np.cos(self.upslope)
        phi_e = np.hypot(vx, vy)
        head_dir = np.arctan2(vx, vy)
        r_head = self.r0 * (1 + phi_e)
        eff = np.zeros_like(phi_e)
        for m, fb in self.behaviour.items():
            sel = self.model == m
            eff[sel] = fb.effective_wind_ms(phi_e[sel])
        lb = length_to_breadth(eff)
        ecc = np.sqrt(np.maximum(0.0, 1 - 1 / lb ** 2)).astype(np.float32)
        self.r_head, self.head_dir, self.ecc, self.lb_map = r_head, head_dir, ecc, lb
        self.inv_ros = []
        n = self.n
        for dr, dc in _OFFS:
            # spread from the source (r+dr, c+dc) to this cell: vector (-dc east, -dr north)
            ang = math.atan2(-dc, -dr)
            ros = ellipse_ros(r_head, ecc, np.cos(ang - head_dir))
            dist = math.hypot(dr, dc) * self.cell
            inv = np.where(self.burnable & (ros > 1e-6), dist / np.maximum(ros, 1e-6), np.inf)
            if abs(dr) + abs(dc) == 3:   # knight move: both cells the line crosses must carry fuel
                sr, sc = int(np.sign(dr)), int(np.sign(dc))
                (a1, a2) = ((0, sc), (dr, sc)) if abs(dc) == 2 else ((sr, 0), (sr, dc))
                ok = _shift(self.burnable, *a1, False) & _shift(self.burnable, *a2, False)
                inv = np.where(ok, inv, np.inf)
            self.inv_ros.append(inv.astype(np.float64))

    def head_ros_ms(self):
        """Mean head-fire rate of spread over the burnable cells near the front (m/s, fire time)."""
        b = self.state == BURNING
        sel = b if b.any() else self.burnable
        return float(np.median(self.r_head[sel])) if sel.any() else 0.0

    def step(self, dt: float):
        self.t += dt
        self._update_wind()
        for _ in range(4):
            cand = np.full(self.t_ign.shape, np.inf)
            arg = np.zeros(self.t_ign.shape, np.int8)
            for k, (dr, dc) in enumerate(_OFFS):
                c = _shift(self.t_ign, dr, dc, np.inf) + self.inv_ros[k]
                better = c < cand
                cand = np.where(better, c, cand)
                arg = np.where(better, k, arg)
            new = (self.state == UNBURNED) & (cand <= self.t)
            if not new.any():
                break
            self.state[new] = BURNING
            self.t_ign[new] = cand[new]
            # flaming time = residence time + time for the front to cross the cell
            k_inv = np.choose(arg, self.inv_ros, mode="clip")
            cross = np.where(np.isfinite(k_inv), k_inv / np.array([math.hypot(*o) for o in _OFFS])[arg] , 30.0)
            self.flame_dur[new] = np.clip(self.tau[new] + cross[new], 8.0, 600.0)
            ros = self.cell / np.maximum(cross[new], 1e-3)
            self.byram[new] = self.ir[new] * ros * self.tau[new]          # kW/m
        done = (self.state == BURNING) & (self.t - self.t_ign > self.flame_dur)
        self.state[done] = BURNED

    def update_temperature(self):
        """Excess surface temperature over ambient (deg C) for the thermal camera."""
        age = self.t - self.t_ign
        temp = np.zeros_like(self.temp)
        b = self.state == BURNING
        peak = 450 + 140 * np.log10(np.maximum(self.byram, 10.0))           # ~600 C (low) .. ~1000 C (intense)
        rise = np.clip(age / 6.0, 0, 1)
        fall = np.clip(1 - (age - 0.7 * self.flame_dur) / (0.3 * self.flame_dur + 1e-3), 0.35, 1)
        temp[b] = (peak * rise * fall)[b]
        d = self.state == BURNED
        since = (age - self.flame_dur)[d]
        smoulder_dur = 120 + 1500 * np.clip(self.heavy[d] / 2.0, 0, 1)      # heavy fuel smoulders longer
        smoulder = (280 + 150 * self.smoulder_hot[d]) * np.exp(-since / smoulder_dur)
        ash = 160 * np.exp(-since / 180.0) + 9.0                             # cooling ash + sun on black ash
        temp[d] = np.maximum(smoulder * np.clip(self.heavy[d] / 0.5 + 0.15, 0, 1), ash)
        self.temp = temp.astype(np.float32)
        self._update_smoke()

    def _update_smoke(self, step_m=6.0, steps=25):
        """Near-ground smoke density on the fire grid: sources = flaming (by intensity) and smouldering
        cells, carried downwind and spreading out (a simple plume model, ~0..3)."""
        if getattr(self, "smoke_off", False):
            return
        src = np.where(self.state == BURNING, np.clip(self.byram / 400.0, 0.2, 2.0), 0.0)
        src = src + np.where((self.state == BURNED) & (self.temp > 120), 0.12, 0.0)
        src = src.astype(np.float32)
        spd, dfrom = self.wind_now
        to = math.radians((dfrom + 180) % 360)
        M = np.float32([[1, 0, math.sin(to) * step_m / self.cell], [0, 1, math.cos(to) * step_m / self.cell]])
        acc = np.zeros_like(src)
        cur = src
        decay = step_m / (50.0 + 15.0 * spd)
        for k in range(steps):
            acc += cur * math.exp(-k * decay)
            cur = cv2.warpAffine(cur, M, (self.n, self.n), flags=cv2.INTER_LINEAR, borderValue=0)
            cur = cv2.GaussianBlur(cur, (0, 0), 0.7)
        self.smoke = np.clip(cv2.GaussianBlur(acc, (0, 0), 1.0) * 0.35, 0, 3).astype(np.float32)

    def advance(self, dt_wall, now=None):
        """Advance by dt_wall seconds of wall time (fire time = dt_wall * time_scale)."""
        dt = dt_wall * self.time_scale
        while dt > 1e-9:
            h = min(dt, 2.0)
            self.step(h)
            dt -= h
        self.update_temperature()
        self.record(time.time() if now is None else now)

    def advance_realtime(self):
        now = time.time()
        dt = now - self._wall_last
        self._wall_last = now
        self.advance(dt, now)

    # ------------------------------------------------------------------ truth bookkeeping
    def bearing_extent(self):
        """Max distance (m) of the burned area from the ignition point in 36 bearing bins of 10 deg."""
        rows, cols = np.nonzero(self.state > 0)
        out = np.zeros(36, np.float32)
        if len(rows) == 0:
            return out
        e, n = self.grid_to_enu(rows, cols)
        de, dn = e - self.ign_e, n - self.ign_n
        b = ((np.degrees(np.arctan2(de, dn)) + 5) % 360 // 10).astype(int)
        np.maximum.at(out, b, np.hypot(de, dn).astype(np.float32))
        return out

    def record(self, now):
        self.history.append((now, self.burned_area_m2(), self.bearing_extent()))
        self.history = self.history[-3000:]

    def spread_truth(self, window_s=240.0):
        """Measured head ROS (m/min, wall time), head direction and back ROS from the true fire growth."""
        h = self.history
        if len(h) < 3:
            return None
        h = [x for x in h if x[0] >= h[-1][0] - window_s]
        if len(h) < 3 or h[-1][0] - h[0][0] < 30:
            return None
        t = np.array([x[0] for x in h]) - h[0][0]
        d = np.stack([x[2] for x in h])                    # (T, 36)
        slope = np.polyfit(t, d, 1)[0] * 60                # m/min per bearing
        sm = np.array([np.mean(slope[[(i + j) % 36 for j in (-1, 0, 1)]]) for i in range(36)])
        i = int(np.argmax(sm))
        return {"head_ros": float(sm[i]), "head_dir": float(i * 10), "back_ros": float(max(0.0, sm[(i + 18) % 36])),
                "profile": [round(float(v), 3) for v in sm],
                "growth_m2_min": float(np.polyfit(t, [x[1] for x in h], 1)[0] * 60)}

    def measured_head_ros(self, window_s=240):
        s = self.spread_truth(window_s)
        return s["head_ros"] if s else None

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
        ext = self.spread_truth()
        sp = ext
        model_ros = self.head_ros_ms() * 60 * self.time_scale
        wind_to = (self.wind_from + 180) % 360
        front = burning & (self.byram > 0)
        return {
            "fire_time_s": round(self.t, 1),
            "area_m2": self.burned_area_m2(),
            "perimeter_m": round(self._perimeter_m(), 1),
            "active_front_cells": int(burning.sum()),
            "head_ros_m_per_min": round(sp["head_ros"] if sp else model_ros, 2),
            "back_ros_m_per_min": round(sp["back_ros"], 2) if sp and sp.get("back_ros") is not None else None,
            "model_head_ros_m_per_min": round(model_ros, 2),
            "spread_direction_deg": round(sp["head_dir"], 0) if sp else wind_to,
            "wind_direction_to_deg": wind_to,
            "growth_m2_per_min": round(ext["growth_m2_min"], 1) if ext else None,
            "byram_intensity_kw_m": round(float(np.percentile(self.byram[front], 90)), 0) if front.any() else 0.0,
            "length_to_breadth": round(float(np.median(self.lb_map[self.burnable])), 2),
            "centroid": [float(clat), float(clon)],
            "max_temp_c": float(self.temp.max() + 30),
            "wind_speed_ms": self.wind_speed, "wind_from_deg": self.wind_from,
            "wind_now": [round(self.wind_now[0], 2), round(self.wind_now[1], 1)],
            "time_scale": self.time_scale,
        }

    def _perimeter_m(self):
        m = (self.state > 0).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            return 0.0
        c = max(cs, key=cv2.contourArea)
        return float(cv2.arcLength(c, True) * self.cell)
