"""Turns a recorded mission (tools/record_mission.py) into a frame-by-frame script for Unreal Engine.

Output (in the session folder):
  unreal_mission.json   drone pose, camera, fire emitters and burn scar per video frame
  timeline.json         real mission time of every video frame (shared with make_video.py)

Coordinates are local ENU metres relative to the take-off point (east, north, up above home ground).
The Unreal script converts them with Cesium for Unreal (+X east, +Y south, +Z up, centimetres).
"""
from __future__ import annotations

import bisect
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.geo import LocalFrame  # noqa: E402
from tools.make_video import FPS, Session, speed_fn  # noqa: E402


def flight_timeline(S: Session):
    sp = speed_fn(S)
    t = S.ev.get("TAKEOFF", S.tt[0]) - 6
    t_end = min(S.tt[-1], S.ev.get("LANDED", S.tt[-1]) + 7)
    out = []
    while t < t_end:
        out.append(t)
        t += sp(t) / FPS
    return out


def unwrap_deg(a):
    return np.degrees(np.unwrap(np.radians(a)))


def main(sess_dir):
    sess = Path(sess_dir)
    S = Session(sess)
    cfg = json.loads((sess / "world_config.json").read_text())
    home = cfg["home"]
    F = LocalFrame(home["lat"], home["lon"], home["alt_amsl"])
    T = flight_timeline(S)
    (sess / "timeline.json").write_text(json.dumps(T))

    # --- drone track, interpolated from 5 Hz telemetry
    tel = [x for x in S.tele if x["vehicle"].get("lat")]
    tt = np.array([x["t"] for x in tel])
    lat = np.array([x["vehicle"]["lat"] for x in tel])
    lon = np.array([x["vehicle"]["lon"] for x in tel])
    alt = np.array([max(0.0, x["vehicle"].get("rel_alt", 0.0)) for x in tel])
    yaw = unwrap_deg([x["vehicle"].get("yaw", 0.0) for x in tel])
    pit = np.array([x["vehicle"].get("pitch", 0.0) for x in tel])
    rol = np.array([x["vehicle"].get("roll", 0.0) for x in tel])
    gim = np.array([x.get("gimbal") if x.get("gimbal") is not None else -20.0 for x in tel])
    e_all, n_all = F.to_enu(lat, lon)
    Tn = np.array(T)
    I = lambda arr: np.interp(Tn, tt, arr)  # noqa: E731
    de, dn, du = I(e_all), I(n_all), I(alt)
    dyaw, dpit, drol, dgim = I(yaw), I(pit), I(rol), I(gim)

    # --- fire snapshots
    fire = [json.loads(l) for l in open(sess / "fire.jsonl") if l.strip()]
    ft = [f["t"] for f in fire]

    def fire_at(t):
        i = max(0, min(len(ft) - 1, bisect.bisect_right(ft, t) - 1))
        return fire[i]

    # emitters keyed by ~11 m cell (same as the web view); heights relative to home ground (DEM)
    emitters = {}
    for f in fire:
        for la, lo, inten, size, h in f.get("emitters") or []:
            k = f"{la:.4f},{lo:.4f}"
            if k not in emitters:
                e, n = F.to_enu(la, lo)
                emitters[k] = {"id": len(emitters), "e": round(float(e), 2), "n": round(float(n), 2),
                               "u_dem": round(h - home["alt_amsl"], 2), "keys": []}
    # intensity keys on the video timeline (only where it changes)
    last = {k: None for k in emitters}
    for fi, t in enumerate(T):
        snap = fire_at(t)
        cur = {f"{la:.4f},{lo:.4f}": (inten, size) for la, lo, inten, size, _ in snap.get("emitters") or []}
        for k, em in emitters.items():
            v = cur.get(k)
            val = [round(v[0], 3), round(v[1], 1)] if v else [0.0, 0.0]
            if val != last[k]:
                em["keys"].append([fi, *val])
                last[k] = val

    # burn scar: 10 m cells, frame when each cell first appears inside a burned/active polygon
    import cv2
    scar_res, half = 10.0, 400.0
    c0 = fire[0]["truth"]["centroid"]
    ce, cn = F.to_enu(*c0)
    ce, cn = float(ce), float(cn)
    N = int(2 * half / scar_res)
    first = np.full((N, N), -1, np.int32)
    last_key = None
    for fi, t in enumerate(T):
        snap = fire_at(t)
        if snap["t"] == last_key:
            continue
        last_key = snap["t"]
        m = np.zeros((N, N), np.uint8)
        for poly in (snap.get("burned") or []) + (snap.get("active") or []):
            p = np.array(poly)
            e, n = F.to_enu(p[:, 0], p[:, 1])
            pts = np.column_stack([(e - ce + half) / scar_res, (n - cn + half) / scar_res]).astype(np.int32)
            cv2.fillPoly(m, [pts], 1)
        new = (m > 0) & (first < 0)
        first[new] = fi
    rr, cc = np.nonzero(first >= 0)
    scars = [[round(ce - half + (c + 0.5) * scar_res, 1), round(cn - half + (r + 0.5) * scar_res, 1), int(first[r, c])]
             for r, c in zip(rr, cc)]

    # --- cameras (same shot logic as the web 3D view)
    views = [S.tele_at(t).get("view") or "chase" for t in T]
    cen = []
    for t in T:
        la, lo = fire_at(t)["truth"]["centroid"]
        e, n = F.to_enu(la, lo)
        cen.append((float(e), float(n)))
    cen = np.array(cen)
    fire_u = np.median([em["u_dem"] for em in emitters.values()]) if emitters else 0.0
    t0 = T[0]
    chase_h = math.radians(dyaw[0])
    frames = []
    hp = lambda h, p: np.array([math.cos(p) * math.sin(h), math.cos(p) * math.cos(h), math.sin(p)])  # noqa: E731
    prev_t = T[0]
    for i, t in enumerate(T):
        dt = t - prev_t
        prev_t = t
        drone = np.array([de[i], dn[i], du[i]])
        target_yaw = math.radians(dyaw[i])
        k = 1 - math.exp(-dt * 3.0)
        chase_h += (((target_yaw - chase_h + 3 * math.pi) % (2 * math.pi)) - math.pi) * k
        ts = t - t0
        v = views[i]
        hfov = 70.0
        if v == "fpv":
            d = hp(math.radians(dyaw[i]), math.radians(dgim[i]))
            cam, look, hfov = drone + np.array([0, 0, -0.1]), d, 102.0
        else:
            if v == "pad":
                tgt, h, p, r = drone, math.radians(home.get("heading", 0) + 150) + ts * 0.12, math.radians(-12), 7.0
            elif v == "wide":
                tgt, h, p, r = drone, chase_h + math.radians(70), math.radians(-16), 45.0
            elif v == "cine":
                tgt, h, p, r = np.array([*cen[i], fire_u + 20]), math.radians(200) + ts * 0.035, math.radians(-22), 330.0
                hfov = 60.0
            elif v == "top":
                tgt, h, p, r = np.array([*cen[i], fire_u]), math.radians(225), math.radians(-58), 420.0
                hfov = 60.0
            else:  # chase
                tgt, h, p, r = drone, chase_h, math.radians(-14), 10.0
            look = hp(h, p)
            cam = tgt - r * look
        frames.append({"drone": [round(de[i], 3), round(dn[i], 3), round(du[i], 3), round(dyaw[i] % 360, 2),
                                 round(dpit[i], 2), round(drol[i], 2)],
                       "cam": [round(float(x), 3) for x in cam] + [round(float(x), 5) for x in look],
                       "hfov": hfov, "view": v})

    out = {"origin": {"lat": home["lat"], "lon": home["lon"], "alt_dem": home["alt_amsl"]},
           "fps": FPS, "n_frames": len(T), "date_utc": "2026-05-21T11:15:00Z",
           "fire_centroid_en": cen[-1].tolist(), "fire_u_dem": float(fire_u),
           "frames": frames, "emitters": list(emitters.values()), "scars": scars,
           "scar_cell_m": scar_res}
    (sess / "unreal_mission.json").write_text(json.dumps(out))
    print(f"[export] {len(T)} frames ({len(T) / FPS:.0f}s), {len(emitters)} fire emitters, {len(scars)} scar cells "
          f"-> {sess / 'unreal_mission.json'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else sorted((ROOT / "recordings").glob("2*"))[-1])
