"""Georeferenced fire mapping + fire-behaviour analytics (runs on the RPi5).

Every radiometric thermal frame is projected onto the ground using the EKF pose
(lat/lon/alt/yaw from the H743) and the gimbal angle. Observations are fused into a
georeferenced temperature map. From that map we extract:

  * fire perimeter polygon (GPS vertices), burned/affected area, perimeter length
  * active flaming front polygon(s), hotspots (lat/lon + temperature)
  * time series of area -> growth rate, per-bearing perimeter advance -> rate of
    spread (ROS) + head-fire direction, Byram intensity and flame length estimates
  * projected perimeter in +30 / +60 minutes
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from common.geo import (LocalFrame, bearing_deg, cam_to_enu_matrix, compass, ground_intersect,
                        pixel_rays_enu, polygon_area_m2, polygon_perimeter_m)

SIGMA = 5.670374e-8


class FireMapper:
    def __init__(self, frame: LocalFrame, center_ll, cam_cfg: dict, fire_c=150.0, scar_c=95.0,
                 size_m=900.0, res_m=1.5, terrain=None):
        self.frame = frame
        self.terrain = terrain  # DEM pre-loaded on the Pi (None = flat ground at home altitude)
        self.res = res_m
        self.n = int(size_m / res_m)
        ce, cn = frame.to_enu(*center_ll)
        self.e0, self.n0 = float(ce) - size_m / 2, float(cn) - size_m / 2
        self.cam = cam_cfg
        self.fire_c, self.scar_c = fire_c, scar_c
        self.last_t = np.full((self.n, self.n), np.nan, np.float32)   # latest temperature seen
        self.max_t = np.full((self.n, self.n), -50.0, np.float32)     # max temperature ever seen
        self.seen_at = np.zeros((self.n, self.n), np.float64)
        self.t_start = time.time()
        self.samples = []           # dicts: t, area, perimeter, active_area
        self.front_hist = {}        # bearing -> [(t, distance)]
        self.origin = None          # ENU reference for bearings (first fire centroid)
        self.frames = 0
        self.frp_w = 0.0

    def reset_rates(self):
        """Start rate-of-spread measurement once the whole fire has been mapped (after lap 1),
        otherwise 'newly seen' areas would look like growth."""
        self.samples.clear()
        self.front_hist.clear()
        self.origin = None

    # ------------------------------------------------------------ projection
    def ingest(self, temp_c: np.ndarray, pose: dict, gimbal_pitch: float, t=None):
        """pose: lat, lon, rel_alt (m AGL), yaw (deg)."""
        t = t or time.time()
        h, w = temp_c.shape
        R = cam_to_enu_matrix(pose["yaw"], gimbal_pitch)
        e0, n0 = self.frame.to_enu(pose["lat"], pose["lon"])
        cam = np.array([float(e0), float(n0), float(pose["rel_alt"])])
        rays = pixel_rays_enu(w, h, self.cam["hfov_deg"], R)
        e, n, valid, rng = self._hit(cam, rays, 600)
        ci = ((e - self.e0) / self.res).astype(np.int32)
        ri = ((n - self.n0) / self.res).astype(np.int32)
        ok = valid & (ci >= 0) & (ci < self.n) & (ri >= 0) & (ri < self.n)
        ri, ci, tv = ri[ok], ci[ok], temp_c[ok].astype(np.float32)
        # latest observation per cell = max of the pixels landing in it this frame
        flat = ri * self.n + ci
        cur = np.full(self.n * self.n, -1e9, np.float32)
        np.maximum.at(cur, flat, tv)
        idx = np.unique(flat)
        lt = self.last_t.reshape(-1)
        lt[idx] = cur[idx]
        mt = self.max_t.reshape(-1)
        mt[idx] = np.maximum(mt[idx], cur[idx])
        self.seen_at.reshape(-1)[idx] = t
        # fire radiative power (rough, LWIR saturates at the sensor max): per-pixel ground area
        pix_area = (rng[ok] * math.radians(self.cam["hfov_deg"]) / w) ** 2
        hot = tv > self.fire_c
        if hot.any():
            tk = tv[hot] + 273.15
            self.frp_w = float(np.sum(0.95 * SIGMA * (tk ** 4 - 300.0 ** 4) * pix_area[hot]))
        self.frames += 1
        return int(hot.sum())

    def _hit(self, cam, rays, max_range):
        if self.terrain is not None:
            e, n, _, valid, rng = self.terrain.intersect(cam, rays, max_range)
            return e, n, valid, rng
        return ground_intersect(cam, rays, max_range=max_range)

    @staticmethod
    def detect_in_frame(temp_c, thr, min_px=6):
        """Hot-blob detection in a single thermal frame -> (pixel centroid, n_px, max T) or None."""
        m = (temp_c > thr).astype(np.uint8)
        if m.sum() < min_px:
            return None
        nlab, lab, stats, cents = cv2.connectedComponentsWithStats(m)
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[i, cv2.CC_STAT_AREA] < min_px:
            return None
        return (float(cents[i][0]), float(cents[i][1])), int(stats[i, cv2.CC_STAT_AREA]), float(temp_c.max())

    def pixel_to_ll(self, u, v, pose, gimbal_pitch, w, h):
        R = cam_to_enu_matrix(pose["yaw"], gimbal_pitch)
        e0, n0 = self.frame.to_enu(pose["lat"], pose["lon"])
        ray = pixel_rays_enu(w, h, self.cam["hfov_deg"], R, np.array([u]), np.array([v]))
        e, n, valid, _ = self._hit(np.array([float(e0), float(n0), float(pose["rel_alt"])]), ray, 1500)
        if not valid[0]:
            return None
        lat, lon = self.frame.to_ll(e[0], n[0])
        return float(lat), float(lon)

    # ------------------------------------------------------------ extraction
    def _cells_to_enu(self, pts):
        pts = np.asarray(pts, float)
        return np.column_stack([self.e0 + (pts[:, 0] + 0.5) * self.res, self.n0 + (pts[:, 1] + 0.5) * self.res])

    def _poly_ll(self, enu):
        lat, lon = self.frame.to_ll(enu[:, 0], enu[:, 1])
        return [[round(float(a), 7), round(float(b), 7)] for a, b in zip(lat, lon)]

    def _contours(self, mask, min_area_m2=20):
        m = mask.astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cs:
            if cv2.contourArea(c) * self.res ** 2 < min_area_m2:
                continue
            c = cv2.approxPolyDP(c, 1.0, True)[:, 0, :]
            out.append(self._cells_to_enu(c))
        return sorted(out, key=lambda p: -polygon_area_m2(p))

    def analyse(self, t=None):
        t = t or time.time()
        affected = self.max_t > self.scar_c          # ever hot -> burned or burning
        active = np.nan_to_num(self.last_t, nan=-50) > self.fire_c
        per = self._contours(affected)
        act = self._contours(active, 6)
        if not per:
            return None
        main = per[0]
        area = sum(polygon_area_m2(p) for p in per)
        cen = main.mean(axis=0)
        if self.origin is None:
            self.origin = cen.copy()
        # per-bearing distance from origin to the perimeter (sampled every 10 deg)
        rel = main - self.origin
        ang = (np.degrees(np.arctan2(rel[:, 0], rel[:, 1])) + 360) % 360
        dist = np.hypot(rel[:, 0], rel[:, 1])
        for b in range(0, 360, 10):
            d = np.abs((ang - b + 180) % 360 - 180)
            sel = d < 7
            if sel.any():
                self.front_hist.setdefault(b, []).append((t, float(dist[sel].max())))
        act_area = sum(polygon_area_m2(p) for p in act)
        self.samples.append({"t": t, "area": area, "perimeter": polygon_perimeter_m(main),
                             "active_area": act_area})
        return self.summary(per, act, t)

    def _slope(self, series, window_s=240):
        if len(series) < 3:
            return None
        ts = np.array([s[0] for s in series])
        vs = np.array([s[1] for s in series])
        sel = ts > ts[-1] - window_s
        if sel.sum() < 3 or np.ptp(ts[sel]) < 20:
            return None
        return float(np.polyfit(ts[sel] - ts[sel][0], vs[sel], 1)[0])

    def summary(self, per, act, t):
        main = per[0]
        lat_c, lon_c = self.frame.to_ll(*main.mean(axis=0))
        # rate of spread per bearing (m/min)
        ros = {}
        for b, ser in self.front_hist.items():
            s = self._slope(ser)
            if s is not None:
                ros[b] = max(0.0, s * 60)
        head_b, head_ros = (None, None)
        if ros:
            # smooth over neighbouring bearings to reject noise
            bs = np.array(sorted(ros))
            vs = np.array([ros[b] for b in bs])
            sm = np.array([np.mean(vs[np.abs((bs - b + 180) % 360 - 180) <= 35]) for b in bs])
            i = int(np.argmax(sm))
            head_b, head_ros = float(bs[i]), float(sm[i])
            back = (head_b + 180) % 360
            back_ros = float(np.mean(vs[np.abs((bs - back + 180) % 360 - 180) <= 30])) if len(vs) else 0
        growth = self._slope([(s["t"], s["area"]) for s in self.samples])
        hot = self.hotspots()
        stats = {
            "time_s": round(t - self.t_start, 1),
            "frames": self.frames,
            "centroid": [round(float(lat_c), 7), round(float(lon_c), 7)],
            "area_m2": round(sum(polygon_area_m2(p) for p in per), 1),
            "area_ha": round(sum(polygon_area_m2(p) for p in per) / 1e4, 3),
            "perimeter_m": round(polygon_perimeter_m(main), 1),
            "active_front_area_m2": round(sum(polygon_area_m2(p) for p in act), 1),
            "n_fire_fronts": len(act),
            "max_temp_c": round(float(np.nanmax(np.nan_to_num(self.last_t, nan=-50))), 1),
            "sensor_saturated": bool(np.nanmax(np.nan_to_num(self.last_t, nan=-50)) >= self.cam.get("max_temp_c", 600) - 1),
            "frp_mw": round(self.frp_w / 1e6, 2),
            "growth_m2_per_min": round(growth * 60, 1) if growth is not None else None,
            "head_ros_m_per_min": round(head_ros, 2) if head_ros is not None else None,
            "back_ros_m_per_min": round(back_ros, 2) if head_ros is not None else None,
            "spread_dir_deg": head_b,
            "spread_dir": compass(head_b) if head_b is not None else None,
            "hotspots": hot[:10],
        }
        if head_ros is not None:
            # Byram fireline intensity I = H * w * R  (H=18000 kJ/kg, w~0.6 kg/m2 consumed fuel)
            inten = 18000 * 0.6 * head_ros / 60
            stats["byram_intensity_kw_m"] = round(inten, 0)
            stats["flame_length_m"] = round(0.0775 * inten ** 0.46, 2)
            stats["suppression"] = ("hand crews OK" if inten < 350 else
                                    "engines/dozers needed" if inten < 1700 else
                                    "aerial attack / indirect only" if inten < 3500 else "extreme - no direct attack")
        geo = {
            "perimeter": [self._poly_ll(p) for p in per],
            "active": [self._poly_ll(p) for p in act],
            "projection": self.project(main, ros, [30, 60]),
        }
        return {"stats": stats, "geo": geo}

    def project(self, poly, ros, minutes):
        if not ros or self.origin is None:
            return {}
        bs = np.array(sorted(ros))
        vs = np.array([ros[b] for b in bs])
        rel = poly - self.origin
        ang = (np.degrees(np.arctan2(rel[:, 0], rel[:, 1])) + 360) % 360
        r = np.interp(ang, np.concatenate([bs - 360, bs, bs + 360]), np.tile(vs, 3))
        unit = rel / np.maximum(np.hypot(rel[:, 0], rel[:, 1]), 1e-6)[:, None]
        out = {}
        for mnt in minutes:
            p = poly + unit * (r * mnt)[:, None]
            out[f"+{mnt}min"] = self._poly_ll(p)
        return out

    def hotspots(self, thr=None):
        thr = thr or self.fire_c * 2
        lt = np.nan_to_num(self.last_t, nan=-50).astype(np.float32)
        dil = cv2.dilate(lt, np.ones((9, 9), np.uint8))
        rr, cc = np.nonzero((lt >= dil) & (lt > thr))
        order = np.argsort(-lt[rr, cc])[:25]
        out = []
        for i in order:
            e, n = self._cells_to_enu([[cc[i], rr[i]]])[0]
            lat, lon = self.frame.to_ll(e, n)
            out.append({"lat": round(float(lat), 7), "lon": round(float(lon), 7), "temp_c": round(float(lt[rr[i], cc[i]]), 0)})
        return out

    def threat_to(self, lat, lon, stats):
        """Distance and naive ETA of the head fire to a point (e.g. home / village)."""
        if not stats.get("centroid"):
            return None
        d = None
        c = stats["centroid"]
        from common.geo import haversine_m
        d = haversine_m(c[0], c[1], lat, lon)
        brg = bearing_deg(c[0], c[1], lat, lon)
        eta = None
        if stats.get("head_ros_m_per_min") and stats.get("spread_dir_deg") is not None:
            off = abs((brg - stats["spread_dir_deg"] + 180) % 360 - 180)
            if off < 60 and stats["head_ros_m_per_min"] > 0.05:
                eta = d / (stats["head_ros_m_per_min"] * math.cos(math.radians(off)))
        return {"distance_m": round(d, 0), "bearing_deg": round(brg, 0), "eta_min": round(eta, 1) if eta else None}

    def colour_map_png(self):
        """Georeferenced false-colour of the fused map (for the report)."""
        lt = np.nan_to_num(self.max_t, nan=-50)
        v = np.clip((lt - 20) / 600, 0, 1)
        img = cv2.applyColorMap((v ** 0.5 * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        img[np.isnan(self.last_t)] = (40, 40, 40)
        return cv2.flip(img, 0)  # north up
