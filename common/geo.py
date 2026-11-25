"""Shared geodesy + camera geometry used by the world simulator and the RPi5 brain.

Local frame: ENU (east, north, up) metres, flat-earth tangent plane around an origin
(the home point). Accurate to centimetres over the few-km ranges a mission covers.
"""
from __future__ import annotations

import math
import numpy as np

R_EARTH = 6378137.0


class LocalFrame:
    def __init__(self, lat0: float, lon0: float, alt0: float = 0.0):
        self.lat0, self.lon0, self.alt0 = lat0, lon0, alt0
        self._mlat = math.radians(1.0) * R_EARTH
        self._mlon = self._mlat * math.cos(math.radians(lat0))

    def to_enu(self, lat, lon, alt=None):
        e = (np.asarray(lon) - self.lon0) * self._mlon
        n = (np.asarray(lat) - self.lat0) * self._mlat
        if alt is None:
            return e, n
        return e, n, np.asarray(alt) - self.alt0

    def to_ll(self, e, n):
        lat = self.lat0 + np.asarray(n) / self._mlat
        lon = self.lon0 + np.asarray(e) / self._mlon
        return lat, lon


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R_EARTH * math.asin(math.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def compass(deg: float) -> str:
    pts = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
           "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return pts[int((deg % 360) / 22.5 + 0.5) % 16]


# ---------------------------------------------------------------- camera model

def intrinsics(width: int, height: int, hfov_deg: float):
    fx = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    return fx, fx, width / 2.0, height / 2.0


def cam_to_enu_matrix(yaw_deg: float, gimbal_pitch_deg: float,
                      roll_deg: float = 0.0, pitch_deg: float = 0.0) -> np.ndarray:
    """Rotation taking OpenCV camera vectors (x right, y down, z forward) to ENU.

    gimbal_pitch_deg: 0 = looking at horizon, -90 = straight down (nadir).
    roll/pitch are vehicle attitude; pass 0 for a stabilised gimbal.
    """
    g = math.radians(gimbal_pitch_deg)
    s, c = math.sin(g), math.cos(g)
    # camera axes expressed in the body (NED: x fwd, y right, z down) frame
    x_c = np.array([0.0, 1.0, 0.0])
    z_c = np.array([c, 0.0, -s])
    y_c = np.cross(z_c, x_c)
    R_cb = np.column_stack([x_c, y_c, z_c])

    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    R_bn = Rz @ Ry @ Rx
    R_ne = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=float)  # NED -> ENU
    return R_ne @ R_bn @ R_cb


def pixel_rays_enu(width, height, hfov_deg, R_ce, us=None, vs=None):
    """Unit ray directions (ENU) for pixel centres (full grid if us/vs None)."""
    fx, fy, cx, cy = intrinsics(width, height, hfov_deg)
    if us is None:
        us, vs = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    d = np.stack([(np.asarray(us) - cx) / fx, (np.asarray(vs) - cy) / fy,
                  np.ones_like(np.asarray(us, dtype=float))], axis=-1)
    d = d @ R_ce.T
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def ground_intersect(cam_enu, rays, ground_up=0.0, max_range=3000.0):
    """Intersect rays with horizontal plane u=ground_up. Returns (e, n, valid, range)."""
    h = cam_enu[2] - ground_up
    dz = rays[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dz < -1e-6, h / -dz, np.inf)
    valid = np.isfinite(t) & (t < max_range) & (h > 0)
    t = np.where(valid, t, 0.0)
    e = cam_enu[0] + rays[..., 0] * t
    n = cam_enu[1] + rays[..., 1] * t
    return e, n, valid, t


def polygon_area_m2(pts) -> float:
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def polygon_perimeter_m(pts) -> float:
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)))
