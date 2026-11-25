"""Accuracy evaluation of the fire-mapping brain over many fire scenarios (fast, no SITL).

Each scenario runs the real world models (Rothermel fire on real land cover + DEM, the realistic thermal
camera with servo gimbal, smoke and sensor errors) and the brain's own FireMapper, with the drone flying
the brain's survey orbit and realistic navigation errors (GPS/EKF position random walk, baro drift,
compass yaw bias, telemetry latency, bank angle in turns). At the end of the survey the brain's numbers
are compared with the simulator truth.

    python tools/evaluate.py                 # standard scenario set -> docs/evaluation/
    python tools/evaluate.py --quick         # 3 scenarios
    python tools/evaluate.py --only 2,5      # selected scenarios
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brain.fire_map import FireMapper  # noqa: E402
from common.geo import LocalFrame, haversine_m  # noqa: E402
from common.geodata import resolve_home  # noqa: E402
from common.spread import head_of, theil_sen  # noqa: E402
from common.terrain import TerrainGrid  # noqa: E402
from world.fire_model import FireModel  # noqa: E402
from world.scene import Scene  # noqa: E402
from world.thermal_render import ThermalCamera  # noqa: E402

G = 9.81

# Scenario set: different ignition points (real land cover / slopes around the area), winds, dryness.
SCENARIOS = [
    dict(name="base", wind=4.5, wfrom=225, moist=0.05, ign=(0, 0), seed=2),
    dict(name="calm", wind=1.5, wfrom=200, moist=0.05, ign=(0, 0), seed=3),
    dict(name="strong-wind", wind=7.0, wfrom=250, moist=0.05, ign=(0, 0), seed=4),
    dict(name="north-wind", wind=4.0, wfrom=0, moist=0.06, ign=(120, -80), seed=5),
    dict(name="east-wind", wind=5.0, wfrom=90, moist=0.05, ign=(-150, 60), seed=6),
    dict(name="damp", wind=4.5, wfrom=225, moist=0.09, ign=(200, 150), seed=7),
    dict(name="very-dry", wind=3.5, wfrom=300, moist=0.03, ign=(-100, -150), seed=8),
    dict(name="south-gusty", wind=6.0, wfrom=180, moist=0.05, ign=(250, -200), seed=9, gust=0.4),
    dict(name="west-wind", wind=3.0, wfrom=270, moist=0.04, ign=(-250, 200), seed=10),
    dict(name="nw-moderate", wind=5.0, wfrom=315, moist=0.06, ign=(80, 250), seed=11),
]


class GaussMarkov:
    def __init__(self, rng, sigma, tau, dim=1):
        self.rng, self.sigma, self.tau = rng, sigma, tau
        self.x = rng.normal(0, sigma, dim)

    def step(self, dt):
        a = math.exp(-dt / self.tau)
        self.x = a * self.x + math.sqrt(1 - a * a) * self.rng.normal(0, self.sigma, self.x.shape)
        return self.x


def scenario_cfg(base_cfg, sc, frame):
    cfg = copy.deepcopy(base_cfg)
    f = cfg["fire"]
    ig0 = f["ignition"]
    e, n = frame.to_enu(ig0["lat"], ig0["lon"])
    lat, lon = frame.to_ll(float(e) + sc["ign"][0], float(n) + sc["ign"][1])
    f["ignition"] = {"lat": float(lat), "lon": float(lon)}
    f.update(wind_speed_ms=sc["wind"], wind_from_deg=sc["wfrom"], fuel_moisture=sc["moist"], seed=sc["seed"],
             time_scale=1.0, wind_variability=sc.get("gust", 0.25))
    return cfg


def truth_mask_iou(fire, mapper, geo):
    """IoU between the brain's perimeter polygons and the true burned area (on the fire grid)."""
    if not geo or not geo.get("perimeter"):
        return 0.0
    m = np.zeros((fire.n, fire.n), np.uint8)
    for poly in geo["perimeter"]:
        p = np.array(poly)
        e, n = fire.frame.to_enu(p[:, 0], p[:, 1])
        pts = np.column_stack([(e - fire.e0) / fire.cell, (n - fire.n0) / fire.cell])
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    t = (fire.state > 0).astype(np.uint8)
    t = cv2.morphologyEx(t, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    inter = np.logical_and(m, t).sum()
    union = np.logical_or(m, t).sum()
    return float(inter / max(union, 1))


def extent_from(fire, origin):
    """Max distance (m) of the true burned area from an ENU origin in 36 bearing sectors of 10 deg."""
    rows, cols = np.nonzero(fire.state > 0)
    out = np.zeros(36)
    if len(rows) == 0:
        return out
    e, n = fire.grid_to_enu(rows, cols)
    de, dn = e - origin[0], n - origin[1]
    b = ((np.degrees(np.arctan2(de, dn)) + 365) % 360 // 10).astype(int)
    np.maximum.at(out, b, np.hypot(de, dn))
    return out


def debug_image(path, fire, mapper, geo):
    """Fire grid: grey = true burned, red = true flaming, cyan = brain perimeter, yellow = brain 'ever hot'."""
    n = fire.n
    img = np.zeros((n, n, 3), np.uint8)
    img[fire.state > 0] = (90, 90, 90)
    img[fire.state == 1] = (0, 0, 255)
    ee, nn = np.meshgrid(fire.e0 + (np.arange(n) + 0.5) * fire.cell, fire.n0 + (np.arange(n) + 0.5) * fire.cell)
    ci = ((ee - mapper.e0) / mapper.res).astype(int)
    ri = ((nn - mapper.e0 * 0 - mapper.n0) / mapper.res).astype(int)
    ok = (ci >= 0) & (ci < mapper.n) & (ri >= 0) & (ri < mapper.n)
    hot = np.zeros((n, n), bool)
    hot[ok] = mapper.burned_mask()[ri[ok], ci[ok]]
    img[hot & (fire.state == 0)] = (0, 200, 255)
    for poly in (geo or {}).get("perimeter", []):
        p = np.array(poly)
        e, nn_ = fire.frame.to_enu(p[:, 0], p[:, 1])
        pts = np.column_stack([(e - fire.e0) / fire.cell, (nn_ - fire.n0) / fire.cell])
        cv2.polylines(img, [np.round(pts).astype(np.int32)], True, (255, 255, 0), 1)
    cv2.imwrite(str(path), cv2.resize(cv2.flip(img, 0), (n * 3, n * 3), interpolation=cv2.INTER_NEAREST))



def make_ideal(cam, fire, what=("gimbal", "sensor", "smoke")):
    if "gimbal" in what:
        cam.gimbal.bias_pitch = cam.gimbal.bias_yaw = cam.gimbal.bias_roll = 0.0
        cam.gimbal.tau, cam.gimbal.rate = 1e-3, 1e6
    if "sensor" in what:
        cam.gain, cam.offset, cam.vignette = 1.0, 0.0, cam.vignette * 0
        cam.next_ffc = float("inf")
    if "smoke" in what:
        fire.smoke_off = True


def run(sc, base_cfg, home, scenes, fps=8.0, verbose=True, ideal=(), debug_dir=None):
    frame = LocalFrame(home["lat"], home["lon"], home["alt_amsl"])
    cfg = scenario_cfg(base_cfg, sc, frame)
    key = tuple(round(v, -1) for v in sc["ign"])
    if key not in scenes:
        scenes[key] = Scene(cfg, frame)
    scene = scenes[key]
    rng = np.random.default_rng(1000 + sc["seed"])
    t0 = time.time()
    fire = FireModel(cfg, frame, scene)
    ig = cfg["fire"]["ignition"]
    ie, in_ = (float(v) for v in frame.to_enu(ig["lat"], ig["lon"]))
    cam = ThermalCamera(cfg["cameras"]["thermal"], fire, (ie / 2, in_ / 2), seed=sc["seed"], scene=scene)
    if "cam" in ideal:
        make_ideal(cam, fire)
    else:
        make_ideal(cam, fire, [w for w in ("gimbal", "sensor", "smoke") if w in ideal])

    # transit time from home to the fire at cruise speed (fire keeps growing)
    dist_home = math.hypot(ie, in_)
    t = 0.0
    fire.advance(0.0, now=t)
    transit = dist_home / cfg["mission"]["cruise_speed_ms"] + 25
    while t < transit:
        fire.advance(5.0, now=t + 5.0)
        t += 5.0

    # brain: DEM on the Pi = coarse (SRTM-like 30 m) model of the terrain
    rep = (ig["lat"] + float(rng.normal(0, 2.5e-4)), ig["lon"] + float(rng.normal(0, 3e-4)))  # ~30 m report error
    re_, rn_ = frame.to_enu(*rep)
    terrain = TerrainGrid.from_dem(frame, (float(re_) / 2, float(rn_) / 2), 4000.0, 30.0)
    mc = cfg["mission"]
    mapper = FireMapper(frame, rep, cfg["cameras"]["thermal"], cfg["cameras"]["fire_threshold_c"], terrain=terrain)
    thr = cfg["cameras"]["fire_threshold_c"]

    # navigation error models (ArduPilot EKF3 with a consumer GNSS + compass + baro)
    pos_err = GaussMarkov(rng, 0.7, 60.0, 2)
    alt_err = GaussMarkov(rng, 0.8, 120.0, 1)
    yaw_bias = float(rng.normal(0, 1.2))
    yaw_noise = GaussMarkov(rng, 0.3, 5.0, 1)       # smooth EKF yaw error on top of the compass bias
    lat_s = 0.06  # telemetry latency (s)
    if "nav" in ideal:
        pos_err.sigma = alt_err.sigma = 0.0
        pos_err.x[:] = 0
        alt_err.x[:] = 0
        yaw_bias, lat_s = 0.0, 0.0

    # start on the circle on the side facing home, looking at the reported location
    alt = mc["survey_alt_m"]
    R = mc["survey_min_radius_m"]
    phi = math.atan2(-in_, -ie)
    ce, cn = float(re_), float(rn_)
    pe, pn = ce + R * math.cos(phi), cn + R * math.sin(phi)
    speed = mc["survey_speed_ms"]
    center_ll, stats, geo = None, None, None
    acc, last_phi, laps = 0.0, None, 0
    dt = 1.0 / fps
    t_start = t
    last_an, fire_acc = -10.0, 0.0
    t_lap1 = None
    t_lap1_fire = None
    truth_ext = []          # (t, per-bearing extent of the TRUE burned area from the brain's origin)
    hist = []
    while t - t_start < mc["max_survey_minutes"] * 60:
        # --- brain decides centre / radius (same rules as brain/main.py)
        if stats:
            center = frame.to_enu(*stats["centroid"])
            R = max(mc["survey_min_radius_m"], 1.6 * math.sqrt(stats["area_m2"] / math.pi) + 40)
        elif center_ll:
            center = frame.to_enu(*center_ll)
        else:
            center = (re_, rn_)
        ce, cn = float(center[0]), float(center[1])
        # --- vehicle kinematics: fly around the circle, converge radially at <= 2 m/s
        ph = math.atan2(pn - cn, pe - ce)
        rcur = math.hypot(pe - ce, pn - cn)
        ph += speed * dt / max(rcur, 10.0)
        rnew = rcur + max(-2 * dt, min(2 * dt, R - rcur))
        npe, npn = ce + rnew * math.cos(ph), cn + rnew * math.sin(ph)
        ve, vn = (npe - pe) / dt, (npn - pn) / dt
        pe, pn = npe, npn
        if last_phi is not None:
            acc += (ph - last_phi + math.pi) % (2 * math.pi) - math.pi
        last_phi = ph
        yaw = math.degrees(math.atan2(ce - pe, cn - pn)) % 360
        roll = -math.degrees(math.atan(speed ** 2 / max(rnew, 10) / G)) + float(rng.normal(0, 0.8))  # bank into turn
        pitch = float(rng.normal(2.0, 0.6))                                                         # nose down cruise
        if "roll" in ideal:
            roll = pitch = 0.0
        dh = float(terrain.height(np.array([ce]), np.array([cn]))[0])     # brain's DEM: fire ground vs home
        hgt = float(alt) + dh                                              # survey height above the fire ground
        gimbal = -math.degrees(math.atan2(alt, max(rcur, 10)))
        # --- world: fire + thermal frame from the TRUE pose
        fire_acc += dt
        if fire_acc >= 1.0:
            fire.advance(fire_acc, now=t)
            fire_acc = 0.0
        temp = cam.render((pe, pn, hgt), yaw, gimbal, roll=roll, pitch=pitch, t=t)
        # --- brain: pose from the EKF (errors + latency)
        pe_err = pos_err.step(dt)
        a_err = alt_err.step(dt)[0]
        lat, lon = frame.to_ll(pe - ve * lat_s + pe_err[0], pn - vn * lat_s + pe_err[1])
        pose = {"lat": float(lat), "lon": float(lon), "rel_alt": hgt + a_err,
                "yaw": (yaw + yaw_bias + (0 if "nav" in ideal else float(yaw_noise.step(dt)[0]))) % 360,
                "roll": roll, "pitch": pitch}
        if center_ll is None:
            det = FireMapper.detect_in_frame(temp, thr)
            if det:
                (u, v), npx, tmax = det
                ll = mapper.pixel_to_ll(u, v, pose, gimbal, temp.shape[1], temp.shape[0])
                if ll:
                    center_ll = ll
        mapper.ingest(temp, pose, gimbal, t=t)
        if t - last_an >= 3.0:
            res = mapper.analyse(t=t)
            if res:
                stats, geo = res["stats"], res["geo"]
                hist.append((t - t_start, stats.get("area_m2"), stats.get("head_ros_m_per_min"), fire.burned_area_m2()))
                if t_lap1 is not None and mapper.origin is not None:
                    truth_ext.append((t, extent_from(fire, mapper.origin)))
            last_an = t
        if int(abs(acc) / (2 * math.pi)) > laps:
            laps += 1
            if laps == 1:
                mapper.reset_rates()
                t_lap1 = t
                t_lap1_fire = fire.t
            if laps >= mc["survey_laps"]:
                break
        t += dt
    res = mapper.analyse(t=t)
    if res:
        stats, geo = res["stats"], res["geo"]
    tr = fire.truth()
    if debug_dir:
        Path(debug_dir).mkdir(parents=True, exist_ok=True)
        debug_image(Path(debug_dir) / f"{sc['name']}.png", fire, mapper, geo)
    out = {"scenario": sc["name"], "laps": laps, "survey_s": round(t - t_start), "wall_s": round(time.time() - t0, 1),
           "tilt_learnt": round(mapper.c_pitch, 2), "tilt_true_bias": round(cam.gimbal.bias_pitch, 2)}
    if stats:
        cen_err = haversine_m(stats["centroid"][0], stats["centroid"][1], *tr["centroid"])
        # truth over the same window the brain measured (after lap 1)
        # truth measured the same way as the brain: how fast the TRUE burned area's extent grows in each
        # direction from the brain's own origin, over the same window (after lap 1)
        prof = {}
        if len(truth_ext) >= 6:
            ts = [x[0] for x in truth_ext if x[0] >= t - 240]
            ex = np.array([x[1] for x in truth_ext if x[0] >= t - 240])
            for b in range(36):
                s_ = theil_sen(ts, ex[:, b]) if len(ts) >= 6 else None
                if s_ is not None:
                    prof[b * 10] = max(0.0, s_ * 60)
        hb, hr, _ = head_of(prof)
        ros_b, ros_t = stats.get("head_ros_m_per_min"), (round(hr, 2) if hr is not None else tr["head_ros_m_per_min"])
        dir_b, dir_t = stats.get("spread_dir_deg"), (hb if hb is not None else tr["spread_direction_deg"])
        dir_ok = None
        if prof and dir_b is not None:
            bs = np.array(sorted(prof)); vs = np.array([prof[b] for b in bs])
            at = float(np.interp(dir_b, np.concatenate([bs - 360, bs, bs + 360]), np.tile(vs, 3)))
            dir_ok = bool(at >= 0.8 * vs.max())
        out.update({
            "area_brain": stats["area_m2"], "area_true": tr["area_m2"],
            "area_err_pct": round(100 * (stats["area_m2"] - tr["area_m2"]) / max(tr["area_m2"], 1), 1),
            "perim_brain": stats["perimeter_m"], "perim_true": tr["perimeter_m"],
            "iou": round(truth_mask_iou(fire, mapper, geo), 3),
            "centroid_err_m": round(cen_err, 1),
            "ros_brain": ros_b, "ros_true": ros_t,
            "ros_err_pct": round(100 * (ros_b - ros_t) / max(ros_t, 0.1), 1) if ros_b is not None else None,
            "dir_brain": dir_b, "dir_true": dir_t,
            "dir_err_deg": round(abs((dir_b - dir_t + 180) % 360 - 180), 0) if dir_b is not None else None,
            "dir_ok": dir_ok,
            "intensity_brain": stats.get("byram_intensity_kw_m"), "intensity_true": tr["byram_intensity_kw_m"],
        })
    if verbose:
        print(json.dumps(out))
    return out


def summarise(rows):
    def stat(k, absval=True):
        v = np.array([abs(r[k]) if absval else r[k] for r in rows if r.get(k) is not None], float)
        return (float(np.mean(v)), float(np.median(v)), float(np.max(v))) if len(v) else (None, None, None)
    s = {}
    for k in ("area_err_pct", "ros_err_pct", "dir_err_deg", "centroid_err_m"):
        s[k] = dict(zip(("mean_abs", "median_abs", "max_abs"), stat(k)))
    s["area_bias_pct"] = float(np.mean([r["area_err_pct"] for r in rows if r.get("area_err_pct") is not None]))
    s["ros_bias_pct"] = float(np.mean([r["ros_err_pct"] for r in rows if r.get("ros_err_pct") is not None]))
    oks = [r["dir_ok"] for r in rows if r.get("dir_ok") is not None]
    s["dir_ok_pct"] = 100.0 * sum(oks) / max(len(oks), 1)
    s["iou"] = dict(zip(("mean", "median", "min"), (float(np.mean([r["iou"] for r in rows])),
                                                    float(np.median([r["iou"] for r in rows])),
                                                    float(np.min([r["iou"] for r in rows])))))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--out", default=str(ROOT / "docs" / "evaluation"))
    ap.add_argument("--ideal", default="", help="comma list of error sources to switch off: cam,nav,roll")
    ap.add_argument("--debug", default=None, help="folder for debug images")
    a = ap.parse_args()
    base = json.loads((ROOT / "config.json").read_text())
    home = resolve_home(base)
    sel = SCENARIOS[:3] if a.quick else SCENARIOS
    if a.only:
        idx = [int(x) for x in a.only.split(",")]
        sel = [SCENARIOS[i] for i in idx]
    scenes = {}
    ideal = tuple(x for x in a.ideal.split(",") if x)
    rows = [run(sc, base, home, scenes, a.fps, ideal=ideal, debug_dir=a.debug) for sc in sel]
    summ = summarise(rows)
    print(json.dumps(summ, indent=1))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"scenarios": rows, "summary": summ}, indent=1))


if __name__ == "__main__":
    main()
