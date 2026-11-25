"""VTX video compositor (what the Pi 5 sends to the analog VTX -> receiver -> phone).

FPV (Pi camera) as background, radiometric thermal picture-in-picture, AR fire
perimeter drawn on the live video, and an OSD with telemetry + fire analytics.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from common.geo import cam_to_enu_matrix, compass, intrinsics

W, H = 720, 540
FONT = cv2.FONT_HERSHEY_SIMPLEX


def txt(img, s, org, scale=0.5, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def thermal_vis(temp, fire_c=150.0, w=256, h=192):
    lo = float(np.percentile(temp, 2))
    hi = max(lo + 15, float(temp.max()))
    v = np.clip((temp - lo) / (hi - lo), 0, 1) ** 0.6
    img = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
    m = cv2.resize((temp > fire_c).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cs, -1, (255, 255, 255), 1, cv2.LINE_AA)
    y, x = np.unravel_index(int(np.argmax(temp)), temp.shape)
    px, py = int((x + 0.5) * w / temp.shape[1]), int((y + 0.5) * h / temp.shape[0])
    cv2.drawMarker(img, (px, py), (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
    return img, (lo, hi), float(temp.max())


def project_ll(frame, polys_ll, pose, gimbal, hfov, w, h, terrain=None):
    """Project ground polygons (lat/lon) into the FPV image."""
    R = cam_to_enu_matrix(pose["yaw"], gimbal)
    fx, fy, cx, cy = intrinsics(w, h, hfov)
    ce, cn = frame.to_enu(pose["lat"], pose["lon"])
    cam = np.array([float(ce), float(cn), float(pose["rel_alt"])])
    out = []
    for poly in polys_ll:
        p = np.asarray(poly)
        e, n = frame.to_enu(p[:, 0], p[:, 1])
        u = terrain.height(e, n) if terrain is not None else np.zeros_like(e)
        d = np.column_stack([e, n, u]) - cam
        c = d @ R  # ENU -> camera
        if (c[:, 2] <= 1).any():
            continue
        u = fx * c[:, 0] / c[:, 2] + cx
        v = fy * c[:, 1] / c[:, 2] + cy
        out.append(np.column_stack([u, v]).astype(np.int32))
    return out


def compose(rgb, temp, tel, phase, gimbal, stats=None, geo=None, frame=None, cams=None,
            home=None, fire_c=150.0, alert=None, terrain=None):
    if rgb is not None:
        img = cv2.resize(rgb, (W, H))
    else:
        img = np.zeros((H, W, 3), np.uint8)
        txt(img, "PI CAM: NO SIGNAL", (W // 2 - 110, H // 2 - 40), 0.6, (0, 200, 255))

    # AR perimeter over FPV
    if geo and frame is not None and cams:
        for key, col in (("perimeter", (0, 0, 255)), ("active", (0, 200, 255))):
            for pts in project_ll(frame, geo.get(key, []), tel, gimbal, cams["rgb"]["hfov_deg"], W, H, terrain):
                cv2.polylines(img, [pts], True, col, 2, cv2.LINE_AA)

    # thermal PiP
    if temp is not None:
        pip, (lo, hi), tmax = thermal_vis(temp, fire_c)
        ph, pw = pip.shape[:2]
        x0, y0 = W - pw - 8, 8
        img[y0:y0 + ph, x0:x0 + pw] = pip
        cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + pw, y0 + ph), (255, 255, 255), 1)
        txt(img, f"IR  max {tmax:5.0f}C", (x0 + 4, y0 + ph + 16), 0.45, (0, 220, 255))
        bar = cv2.applyColorMap(np.linspace(255, 0, 100).astype(np.uint8)[:, None].repeat(8, 1), cv2.COLORMAP_INFERNO)
        img[y0:y0 + 100, x0 - 14:x0 - 6] = bar
        txt(img, f"{hi:.0f}", (x0 - 50, y0 + 10), 0.35)
        txt(img, f"{lo:.0f}", (x0 - 40, y0 + 100), 0.35)

    # crosshair
    cx, cy = W // 2, H // 2
    cv2.line(img, (cx - 14, cy), (cx - 5, cy), (255, 255, 255), 1)
    cv2.line(img, (cx + 5, cy), (cx + 14, cy), (255, 255, 255), 1)
    cv2.line(img, (cx, cy - 14), (cx, cy - 5), (255, 255, 255), 1)

    # top-left: mode / phase
    armed = "ARMED" if tel.get("armed") else "DISARMED"
    txt(img, f"{tel.get('mode', '--')}  {armed}", (10, 22), 0.55, (0, 255, 0) if tel.get("armed") else (0, 0, 255))
    txt(img, f"MISSION: {phase}", (10, 44), 0.55, (0, 255, 255))
    if alert:
        blink = int(time.time() * 2) % 2 == 0
        if blink:
            txt(img, alert, (W // 2 - 9 * len(alert) // 2, 80), 0.7, (0, 0, 255), 2)

    # bottom telemetry bar
    y = H - 14
    batt = tel.get("batt_pct", -1)
    bcol = (0, 255, 0) if batt > 50 else (0, 255, 255) if batt > 30 else (0, 0, 255)
    txt(img, f"ALT {tel.get('rel_alt', 0):5.1f}m", (10, y))
    txt(img, f"GS {tel.get('gs', 0):4.1f}m/s", (130, y))
    txt(img, f"HDG {tel.get('yaw', 0):03.0f}", (250, y))
    txt(img, f"BAT {batt:3d}% {tel.get('volt', 0):4.1f}V", (340, y), 0.5, bcol)
    txt(img, f"SAT {tel.get('sats', 0)}", (500, y))
    if home:
        txt(img, f"HOME {home:5.0f}m", (580, y))
    txt(img, f"{tel.get('lat', 0):.6f} {tel.get('lon', 0):.6f}", (10, y - 22), 0.45)
    txt(img, f"GMB {gimbal:+.0f}", (250, y - 22), 0.45)

    # fire analytics panel (left side)
    if stats:
        lines = [("FIRE ANALYSIS", (0, 140, 255)),
                 (f"AREA  {stats['area_m2']:7.0f} m2", None),
                 (f"      {stats['area_ha']:7.3f} ha", None),
                 (f"PERIM {stats['perimeter_m']:7.0f} m", None),
                 (f"TMAX  {stats['max_temp_c']:7.0f} C", None),
                 (f"FRP   {stats['frp_mw']:7.2f} MW", None)]
        if stats.get("head_ros_m_per_min") is not None:
            lines += [(f"ROS   {stats['head_ros_m_per_min']:5.1f} m/min", (0, 255, 255)),
                      (f"DIR   {stats['spread_dir_deg']:3.0f} {stats['spread_dir']}", (0, 255, 255)),
                      (f"GROW  {stats['growth_m2_per_min'] or 0:5.0f} m2/min", None),
                      (f"FLAME {stats.get('flame_length_m', 0):5.1f} m", None)]
        else:
            lines += [("ROS   measuring...", (160, 160, 160))]
        lines += [(f"C {stats['centroid'][0]:.5f}", None), (f"  {stats['centroid'][1]:.5f}", None)]
        overlay = img.copy()
        cv2.rectangle(overlay, (6, 58), (196, 66 + 19 * len(lines)), (0, 0, 0), -1)
        img = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
        for i, (s, col) in enumerate(lines):
            txt(img, s, (12, 76 + 19 * i), 0.45, col or (255, 255, 255))
    return img
