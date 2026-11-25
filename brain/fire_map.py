"""Georeferenced fire mapping + fire-behaviour analytics (runs on the RPi5).

Every radiometric thermal frame is projected onto the terrain (DEM on the SD card) using the EKF pose
(lat/lon/alt, yaw, roll from the H743) and the gimbal tilt. Then:

  * frame-to-map registration: each frame's hot pixels are aligned to the recently observed flame front
    (small translation search, smoothed over time). This removes the slowly varying georeferencing
    errors that every real system has (compass yaw bias, camera boresight misalignment, GNSS drift);
  * fusion with evidence counting: a cell is 'burned' only after it was seen hot in several frames;
  * shutter (FFC) freezes - repeated identical frames - are skipped.

From the fused map we extract:
  * fire perimeter polygon (GPS vertices), burned/affected area, perimeter length
  * active flaming front polygon(s), hotspots (lat/lon + temperature)
  * area time series -> growth rate; per-bearing advance of freshly observed perimeter -> rate of spread
    (ROS) and head-fire direction; Byram intensity and flame length estimates
  * projected perimeter in +30 / +60 minutes
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from common.geo import (LocalFrame, bearing_deg, cam_to_enu_matrix, compass, ground_intersect,
                        pixel_rays_enu, polygon_area_m2, polygon_perimeter_m)
from common.spread import head_of, theil_sen

SIGMA = 5.670374e-8
HPA_KJ_M2 = 3500.0   # heat per unit area of a typical grass / litter surface fire (BehavePlus range 1500-4000)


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
        n = self.n
        self.last_t = np.full((n, n), np.nan, np.float32)   # latest temperature seen
        self.max_t = np.full((n, n), -50.0, np.float32)     # max temperature ever seen
        self.k_top = 4
        self.top_t = np.full((self.k_top, n * n), -50.0, np.float32)  # k hottest observations per cell (desc)
        self.seen_at = np.zeros((n, n), np.float64)
        self.hot_at = np.zeros((n, n), np.float64)          # last time the cell was seen above fire_c
        self.hot_hits = np.zeros((n, n), np.uint16)         # number of frames the cell was seen above fire_c
        self.rate_t0 = -np.inf      # start of the rate-of-spread measurement (end of lap 1)
        self.t_start = time.time()
        self.samples = []           # dicts: t, area, perimeter, active_area
        self.front_hist = {}        # bearing -> [(t, distance)]
        self.origin = None          # ENU reference for bearings (first fire centroid)
        self.frames = 0
        self.skipped = 0
        self.frp_w = 0.0
        # georeferencing corrections learnt by registration (online boresight calibration): compass yaw bias and
        # camera mounting / servo errors are constant ANGLES (their ground effect grows with range, so a plain
        # shift can't fix them) + a slowly drifting world-frame offset (GNSS / EKF position drift)
        self.c_yaw = 0.0
        self.c_pitch = 0.0
        self.c_world = np.zeros(2)
        self.corr = np.zeros(2)     # current correction (east, north) metres
        self.corr_n = 0
        self._prev = None
        self.min_hits = 3

    def reset_rates(self):
        """Start rate-of-spread measurement once the whole fire has been mapped (after lap 1),
        otherwise 'newly seen' areas would look like growth."""
        self.samples.clear()
        self.front_hist.clear()
        self.origin = None
        self.rate_t0 = self._now if hasattr(self, "_now") else time.time()

    # ------------------------------------------------------------ projection
    def _project(self, shape, pose, gimbal_pitch, max_range=600, rays_out=False):
        h, w = shape
        R = cam_to_enu_matrix(pose["yaw"] + self.c_yaw, gimbal_pitch + self.c_pitch, pose.get("roll", 0.0), 0.0)
        e0, n0 = self.frame.to_enu(pose["lat"], pose["lon"])
        cam = np.array([float(e0), float(n0), float(pose["rel_alt"])])
        rays = pixel_rays_enu(w, h, self.cam["hfov_deg"], R)
        e, n, valid, rng = self._hit(cam, rays, max_range)
        return (e, n, valid, rng, rays, cam) if rays_out else (e, n, valid, rng)

    def _cells(self, e, n, valid):
        ci = np.floor((e - self.e0) / self.res).astype(np.int32)
        ri = np.floor((n - self.n0) / self.res).astype(np.int32)
        ok = valid & (ci >= 0) & (ci < self.n) & (ri >= 0) & (ri < self.n)
        return ri, ci, ok

    @staticmethod
    def _axes(yaw_deg):
        y = math.radians(yaw_deg)
        fwd = np.array([math.sin(y), math.cos(y)])
        right = np.array([math.cos(y), -math.sin(y)])
        return right, fwd

    def _corr_for(self, yaw_deg=None):
        return self.c_world

    def _ref_map(self, t):
        recent = (t - self.hot_at < 25.0) & (self.hot_hits >= self.min_hits)
        if recent.sum() < 60:
            return None
        return cv2.GaussianBlur(recent.astype(np.float32), (0, 0), 1.0)

    def _register_angles(self, ref, e, n, rays, rng, cam, hot, step=0.25, span=1.5):
        """Yaw / tilt correction (deg) that best aligns this frame's hot pixels with the recent front.
        Small angle changes move each ground point: yaw -> sideways by range * d_yaw, tilt -> along the line of
        sight by slant_range / sin(depression) * d_tilt (far pixels move more than near ones)."""
        if hot.sum() < 25:
            return None
        sel = np.flatnonzero(hot)
        if len(sel) > 1500:
            sel = sel[:: len(sel) // 1500 + 1]
        he = e.ravel()[sel] + self.c_world[0]
        hn = n.ravel()[sel] + self.c_world[1]
        dx, dy = he - cam[0], hn - cam[1]
        rh = np.maximum(np.hypot(dx, dy), 1.0)
        rz = np.maximum(-rays.reshape(-1, 3)[sel, 2], 0.05)
        along = rng.ravel()[sel] / rz                              # m per rad of tilt
        yaw_e, yaw_n = dy, -dx                                     # m per rad of yaw (clockwise)
        tilt_e, tilt_n = dx / rh * along, dy / rh * along
        cand = np.radians(np.arange(-span, span + 1e-6, step))
        best, bscore, s0 = (0.0, 0.0), -1.0, None
        # Circling the fire, a yaw error just rotates the whole map about the fire (every view agrees), so yaw
        # is not observable here - estimating it would let the map wander. Tilt is: it stretches the fire
        # towards / away from the drone differently from each side.
        for a in (0.0,):
            for b in cand:
                ci = np.floor((he + a * yaw_e + b * tilt_e - self.e0) / self.res).astype(np.int32)
                ri = np.floor((hn + a * yaw_n + b * tilt_n - self.n0) / self.res).astype(np.int32)
                ok = (ci >= 0) & (ci < self.n) & (ri >= 0) & (ri < self.n)
                sc = float(ref[ri[ok], ci[ok]].sum())
                if abs(a) < 1e-9 and abs(b) < 1e-9:
                    s0 = sc
                if sc > bscore:
                    best, bscore = (a, b), sc
        if bscore <= 0 or s0 is None:
            return np.zeros(2)          # (no 'clearly better' rule: small consistent gains add up, noise averages out)
        return np.degrees(np.array(best))

    def _register(self, e, n, hot, t, search_m=6.0, ref=None):
        """Translation (east, north) that best aligns this frame's hot pixels with the recently active front."""
        if ref is None:
            ref = self._ref_map(t)
        if ref is None or hot.sum() < 25:
            return None
        he, hn = e[hot] + self.corr[0], n[hot] + self.corr[1]
        ri, ci, ok = self._cells(he, hn, np.ones(he.shape, bool))
        ri, ci = ri[ok], ci[ok]
        if len(ri) < 25:
            return None
        cells = np.unique(ri * self.n + ci)
        ri, ci = cells // self.n, cells % self.n
        s = int(round(search_m / self.res))
        best, bscore, scores = (0, 0), -1.0, {}
        for dr in range(-s, s + 1):
            rr = np.clip(ri + dr, 0, self.n - 1)
            for dc in range(-s, s + 1):
                sc = float(ref[rr, np.clip(ci + dc, 0, self.n - 1)].sum())
                scores[(dr, dc)] = sc
                if sc > bscore:
                    best, bscore = (dr, dc), sc
        if bscore <= 0:
            return None
        if best != (0, 0) and bscore < 1.02 * scores[(0, 0)]:
            best, bscore = (0, 0), scores[(0, 0)]      # not clearly better: don't move
        # sub-cell refinement (parabola through neighbours)
        def para(a, b, c):
            d = a - 2 * b + c
            return 0.0 if abs(d) < 1e-9 else float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
        dr, dc = best
        fr = para(scores.get((dr - 1, dc), bscore), bscore, scores.get((dr + 1, dc), bscore))
        fc = para(scores.get((dr, dc - 1), bscore), bscore, scores.get((dr, dc + 1), bscore))
        return np.array([(dc + fc) * self.res, (dr + fr) * self.res])

    def ingest(self, temp_c: np.ndarray, pose: dict, gimbal_pitch: float, t=None):
        """pose: lat, lon, rel_alt (m above home), yaw, roll (deg)."""
        t = t or time.time()
        self._now = t
        if self._prev is not None and temp_c.shape == self._prev.shape and np.array_equal(temp_c, self._prev):
            self.skipped += 1          # shutter / FFC freeze: same frame again, the pose has moved on
            return 0
        self._prev = temp_c.copy()
        h, w = temp_c.shape
        if -(gimbal_pitch + self.c_pitch) < 20.0:
            return 0   # shallow look (fire far ahead): geolocation too uncertain for the map (detection still works)
        tv_all = temp_c.astype(np.float32)
        ref = self._ref_map(t)
        if ref is not None:
            e, n, valid, rng, rays, cam = self._project(temp_c.shape, pose, gimbal_pitch, rays_out=True)
            dang = self._register_angles(ref, e, n, rays, rng, cam, valid & (tv_all > self.fire_c))
            if dang is not None:
                # boresight angles are constant: learn fast at first, then slowly (also while measuring spread)
                self.corr_n += 1
                a = 0.01 if self.rate_t0 > -np.inf else max(0.04, 1.0 / self.corr_n)
                self.c_yaw += a * float(dang[0])
                # weak prior towards 0 and a physical limit (servo trim / mount errors are ~1 deg, not more)
                self.c_pitch = float(np.clip(self.c_pitch + a * float(dang[1]) - 0.1 * a * self.c_pitch, -1.5, 1.5))
        e, n, valid, rng = self._project(temp_c.shape, pose, gimbal_pitch)
        hot_px = valid & (tv_all > self.fire_c)
        self.corr = self._corr_for()
        d = self._register(e, n, hot_px, t, ref=ref) if ref is not None else None
        if d is not None:
            # GNSS / EKF drift is a few metres: bounded, slowly pulled back towards 0
            self.c_world = self.c_world + 0.04 * d - 0.002 * self.c_world
            nrm = float(np.hypot(*self.c_world))
            if nrm > 8.0:
                self.c_world *= 8.0 / nrm
            self.corr = self._corr_for()
        e = e + self.corr[0]
        n = n + self.corr[1]
        ri, ci, ok = self._cells(e, n, valid)
        ri, ci, tv = ri[ok], ci[ok], tv_all[ok]
        # latest observation per cell = max of the pixels landing in it this frame
        flat = ri * self.n + ci
        cur = np.full(self.n * self.n, -1e9, np.float32)
        np.maximum.at(cur, flat, tv)
        idx = np.unique(flat)
        lt = self.last_t.reshape(-1)
        lt[idx] = cur[idx]
        mt = self.max_t.reshape(-1)
        mt[idx] = np.maximum(mt[idx], cur[idx])
        # insert into the per-cell top-k list (robust peak: one stray mis-registered frame can't make a cell hot)
        v = cur[idx]
        top = self.top_t[:, idx]
        for k in range(self.k_top):
            ins = v > top[k]
            if not ins.any():
                continue
            top[k + 1:, ins] = top[k:-1, ins].copy() if k < self.k_top - 1 else top[k + 1:, ins]
            top[k, ins] = v[ins]
            v = np.where(ins, -1e9, v)
        self.top_t[:, idx] = top
        self.seen_at.reshape(-1)[idx] = t
        hot_idx = idx[cur[idx] > self.fire_c]
        self.hot_hits.reshape(-1)[hot_idx] += 1
        self.hot_at.reshape(-1)[hot_idx] = t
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
        R = cam_to_enu_matrix(pose["yaw"] + self.c_yaw, gimbal_pitch + self.c_pitch, pose.get("roll", 0.0), 0.0)
        e0, n0 = self.frame.to_enu(pose["lat"], pose["lon"])
        ray = pixel_rays_enu(w, h, self.cam["hfov_deg"], R, np.array([u]), np.array([v]))
        cam = np.array([float(e0), float(n0), float(pose["rel_alt"])])
        if self.terrain is not None:   # exact marching: a detection is often a shallow, far-away ray
            e, n, _, valid, rng = self.terrain.march(cam, ray.reshape(-1, 3), 2000.0)
        else:
            e, n, valid, rng = self._hit(cam, ray, 2000)
            e, n, valid, rng = np.ravel(e), np.ravel(n), np.ravel(valid), np.ravel(rng)
        if not valid[0]:
            return None
        c = self._corr_for()
        lat, lon = self.frame.to_ll(e[0] + c[0], n[0] + c[1])
        self.last_fix = {"range_m": float(rng[0]), "depression_deg": float(-math.degrees(math.asin(np.clip(ray.reshape(-1, 3)[0, 2], -1, 1))))}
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
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out = []
        for c in cs:
            if cv2.contourArea(c) * self.res ** 2 < min_area_m2:
                continue
            c = cv2.approxPolyDP(c, 0.8, True)[:, 0, :]
            out.append(self._cells_to_enu(c))
        return sorted(out, key=lambda p: -polygon_area_m2(p))

    def burned_mask(self):
        """Burned / burning cells with the edge at half maximum (FWHM).

        Blurred, partly covered flame pixels make a hot halo around the real edge. A cell counts as burned
        when it was seen above the fire threshold in >= min_hits frames AND its peak temperature reached at
        least half way between the background and the strongest flame nearby (~10 m). That puts the edge
        where flames covered ~50 % of a pixel, for strong head fires and weak backing fires alike."""
        hot = self.hot_hits >= self.min_hits
        robust = self.top_t[-1].reshape(self.n, self.n)           # k-th hottest observation of each cell
        mt = np.where(hot, robust, -50.0).astype(np.float32)
        peak = cv2.dilate(mt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        # a saturated sensor hides the real flame temperature (~900-1000 C): don't let 600 C set the edge
        sat = self.cam.get("max_temp_c", 600) - 2
        peak = np.where(peak >= sat, 950.0, peak)
        seen = ~np.isnan(self.last_t) & ~hot
        amb = float(np.median(self.max_t[seen])) if seen.any() else 30.0
        m = (hot & (robust >= amb + 0.5 * (peak - amb))).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        # The interior burned before we arrived and has cooled; what we see hot is the ring of flames
        # around it, which can have small gaps (weak backing fire, a moment out of view). Bridge gaps up
        # to ~13 m to find the enclosed interior and count it as burned (the bridges themselves and the
        # bays between flame fingers are not added).
        closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        burned = (m > 0) | self._holes(closed)
        # Where the ring is open wider (a back edge that burned out long ago), use the burn scar: black ash
        # in the sun stays several degrees warmer than unburned ground. Bridge up to ~40 m and add the warm cells
        # that end up enclosed - unburned ground in a bay of the fire and hot roads along its edge stay out.
        lt = np.nan_to_num(self.last_t, nan=-50.0)
        bg = float(np.median(lt[seen & (lt > -40)])) if (seen & (lt > -40)).any() else 30.0
        warm = (lt > bg + 7.0) & ~np.isnan(self.last_t)
        big = cv2.morphologyEx(burned.astype(np.uint8), cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27)))
        scar = warm & self._holes(big)      # enclosed interior only: a sun-hot road next to the fire stays out
        scar = cv2.morphologyEx(scar.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        burned = burned | scar
        closed = cv2.morphologyEx(burned.astype(np.uint8), cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        return burned | self._holes(closed)

    @staticmethod
    def _holes(mask):
        """Cells enclosed by the mask (not reachable from the map border)."""
        inv = (mask == 0).astype(np.uint8)
        ff = inv.copy()
        h, w = ff.shape
        cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 2)
        return ff == 1

    def analyse(self, t=None):
        t = t or time.time()
        affected = self.burned_mask()
        active = (np.nan_to_num(self.last_t, nan=-50) > self.fire_c) & (t - self.hot_at < 6.0) & affected
        per = self._contours(affected)
        act = self._contours(active, 6)
        if not per:
            return None
        main = per[0]
        area = sum(polygon_area_m2(p) for p in per)
        cen = self.centroid([main])
        if self.origin is None:
            self.origin = cen.copy()
        # per-bearing extent of the burned area from the origin (10 deg sectors), only where the outer
        # edge was freshly observed (otherwise an unseen sector would look like a stalled front)
        rr, cc = np.nonzero(affected)
        ce_ = self.e0 + (cc + 0.5) * self.res - self.origin[0]
        cn_ = self.n0 + (rr + 0.5) * self.res - self.origin[1]
        dist = np.hypot(ce_, cn_)
        sec = ((np.degrees(np.arctan2(ce_, cn_)) + 365) % 360 // 10).astype(int)
        far = np.full(36, -1.0)
        np.maximum.at(far, sec, dist)
        for b in range(36):
            if far[b] <= 0:
                continue
            edge = (sec == b) & (dist >= far[b] - 2 * self.res)
            if (t - self.seen_at[rr[edge], cc[edge]] < 4.0).mean() > 0.6:
                self.front_hist.setdefault(b * 10, []).append((t, float(far[b])))
        act_area = sum(polygon_area_m2(p) for p in act)
        self.samples.append({"t": t, "area": area, "perimeter": polygon_perimeter_m(main),
                             "active_area": act_area})
        return self.summary(per, act, t)

    @staticmethod
    def centroid(polys):
        """Area-weighted centroid of polygons (ENU)."""
        sa, sx, sy = 0.0, 0.0, 0.0
        for p in polys:
            x, y = p[:, 0], p[:, 1]
            x1, y1 = np.roll(x, -1), np.roll(y, -1)
            cr = x * y1 - x1 * y
            a = cr.sum() / 2
            if abs(a) < 1e-9:
                continue
            sa += a
            sx += ((x + x1) * cr).sum() / 6
            sy += ((y + y1) * cr).sum() / 6
        if abs(sa) < 1e-9:
            return np.mean(np.vstack(polys), axis=0)
        return np.array([sx / sa, sy / sa])

    def _slope(self, series, window_s=240, robust=True):
        """Slope of a time series over the last window: Theil-Sen (median of pairwise slopes), which
        ignores jumps such as a separate burning patch merging with the main fire."""
        if len(series) < 6:
            return None
        ts = np.array([s[0] for s in series])
        vs = np.array([s[1] for s in series])
        sel = ts > ts[-1] - window_s
        ts, vs = ts[sel], vs[sel]
        if len(ts) < 6 or np.ptp(ts) < 45:
            return None
        if not robust:
            return float(np.polyfit(ts - ts[0], vs, 1)[0])
        return theil_sen(ts, vs)

    def summary(self, per, act, t):
        main = per[0]
        lat_c, lon_c = self.frame.to_ll(*self.centroid(per))
        # rate of spread per bearing (m/min): robust slope of the burned area's extent in each direction
        ros = {}
        for b, ser in self.front_hist.items():
            s = self._slope(ser)
            if s is not None:
                ros[b] = max(0.0, s * 60)
        head_b, head_ros, back_ros = head_of(ros)
        growth = self._slope([(s["t"], s["area"]) for s in self.samples])
        hot = self.hotspots()
        area = sum(polygon_area_m2(p) for p in per)
        stats = {
            "time_s": round(t - self.t_start, 1),
            "frames": self.frames,
            "centroid": [round(float(lat_c), 7), round(float(lon_c), 7)],
            "area_m2": round(area, 1),
            "area_ha": round(area / 1e4, 3),
            "perimeter_m": round(polygon_perimeter_m(main), 1),
            "active_front_area_m2": round(sum(polygon_area_m2(p) for p in act), 1),
            "n_fire_fronts": len(act),
            "max_temp_c": round(float(np.nanmax(np.nan_to_num(self.last_t, nan=-50))), 1),
            "sensor_saturated": bool(np.nanmax(np.nan_to_num(self.last_t, nan=-50)) >= self.cam.get("max_temp_c", 600) - 1),
            "frp_mw": round(self.frp_w / 1e6, 2),
            "growth_m2_per_min": round(growth * 60, 1) if growth is not None else None,
            "head_ros_m_per_min": round(head_ros, 2) if head_ros is not None else None,
            "back_ros_m_per_min": round(back_ros, 2) if back_ros is not None else None,
            "spread_dir_deg": head_b,
            "spread_dir": compass(head_b) if head_b is not None else None,
            "boresight_correction_deg": [round(self.c_yaw, 2), round(self.c_pitch, 2)],
            "georef_correction_m": [round(float(self.c_world[0]), 2), round(float(self.c_world[1]), 2)],
            "hotspots": hot[:10],
        }
        if head_ros is not None:
            # Byram fireline intensity I = HPA * R (heat per unit area x rate of spread)
            inten = HPA_KJ_M2 * head_ros / 60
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
