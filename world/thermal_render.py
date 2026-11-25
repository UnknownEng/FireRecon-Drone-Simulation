"""Radiometric LWIR camera simulator (e.g. InfiRay P2 Pro / Topdon TC001 class sensor).

Ray-casts every sensor pixel onto the terrain, samples the true surface temperature (land-surface
temperature from land cover + fire excess temperature) and then applies what a real airborne thermal
camera suffers from:
  * 1-axis tilt servo gimbal: slew-rate limit + lag, boresight misalignment, vibration jitter;
    roll is NOT stabilised (the camera rolls with the drone), vehicle pitch is compensated with lag
  * smoke plume drifting downwind: LWIR extinction + emission of the warm smoke
  * atmospheric transmission over the slant range
  * optics blur, vignetting, fixed-pattern + temporal noise (NETD), radiometric gain/offset error,
    slow offset drift and shutter (FFC) freezes every 1-2 minutes
  * the sensor's measurement range (saturation)
Output: float32 degrees Celsius, HxW.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from common.geo import cam_to_enu_matrix, ground_intersect, pixel_rays_enu
from world.fire_model import FireModel, _fbm


class ServoGimbal:
    """Tilt servo: rate-limited, first-order lag, constant boresight error, small vibration jitter."""

    def __init__(self, rng, rate_dps=90.0, tau_s=0.15):
        self.rate, self.tau = rate_dps, tau_s
        self.angle, self.t = None, None
        self.bias_pitch = float(rng.normal(0.0, 0.6))     # deg, mounting / servo trim error
        self.bias_yaw = float(rng.normal(0.0, 0.6))
        self.bias_roll = float(rng.normal(0.0, 0.4))
        self.rng = rng

    def update(self, cmd_deg, vehicle_pitch_deg, t):
        # the servo compensates vehicle pitch (AP mount stabilisation), so the target is cmd - pitch
        if self.angle is None:
            self.angle, self.t = cmd_deg, t
        dt = max(0.0, min(0.5, t - self.t))
        self.t = t
        alpha = 1 - math.exp(-dt / self.tau) if dt > 0 else 0.0
        step = (cmd_deg - self.angle) * alpha
        step = max(-self.rate * dt, min(self.rate * dt, step))
        self.angle += step
        # residual: stabilisation lags the vehicle's pitch changes by ~ tau
        jitter = self.rng.normal(0, 0.12, 2)
        return self.angle + self.bias_pitch + jitter[0], self.bias_yaw + jitter[1]


class ThermalCamera:
    def __init__(self, cam_cfg: dict, fire: FireModel, home_enu_center=(0.0, 0.0), seed=3, scene=None):
        self.w, self.h = cam_cfg["width"], cam_cfg["height"]
        self.hfov = cam_cfg["hfov_deg"]
        self.max_t = cam_cfg.get("max_temp_c", 600)
        self.fire = fire
        rng = np.random.default_rng(seed)
        # ambient land-surface temperature map: 4 km x 4 km @ 4 m
        self.amb_res = 4.0
        self.amb_n = 1000
        cx, cy = home_enu_center
        self.amb_e0 = cx - self.amb_n * self.amb_res / 2
        self.amb_n0 = cy - self.amb_n * self.amb_res / 2
        base = _fbm((self.amb_n, self.amb_n), rng, octaves=6, base=4)
        roads = _fbm((self.amb_n, self.amb_n), rng, octaves=2, base=60)
        self.ambient = (24 + 14 * base).astype(np.float32)
        self.ambient[np.abs(roads - 0.5) < 0.01] += 11  # sun-heated asphalt / roofs
        self.terrain = scene.terrain if scene is not None else None
        if scene is not None:
            # afternoon land-surface temperature from real land cover: paved/roofs hot, trees cool
            ee, nn = np.meshgrid(self.amb_e0 + (np.arange(self.amb_n) + 0.5) * self.amb_res,
                                 self.amb_n0 + (np.arange(self.amb_n) + 0.5) * self.amb_res)
            _, cov = scene.fuel_and_cover(ee, nn)
            lat, lon = fire.frame.to_ll(ee, nn)
            s, w, n_, e_ = scene.bbox
            inside = ((lat > s) & (lat < n_) & (lon > w) & (lon < e_)).astype(np.float32)
            inside = cv2.GaussianBlur(inside, (0, 0), 6)
            lst = (29 + 17 * cov["paved"] + 10 * cov["dry"] + 2 * cov["grass"] - 5 * cov["canopy"]
                   + 3 * (base - 0.5)).astype(np.float32)
            lst = cv2.GaussianBlur(lst, (0, 0), 0.6)
            self.ambient = (inside * lst + (1 - inside) * self.ambient).astype(np.float32)
        # fine flame texture (0.5 m) tiled
        self.detail = (0.55 + 0.9 * _fbm((512, 512), rng, octaves=4, base=4)).astype(np.float32)
        # sensor non-idealities
        self.fpn = rng.normal(0, 0.25, (self.h, self.w)).astype(np.float32)
        yy, xx = np.mgrid[0:self.h, 0:self.w]
        r2 = ((xx - self.w / 2) / (self.w / 2)) ** 2 + ((yy - self.h / 2) / (self.h / 2)) ** 2
        self.vignette = (0.9 * r2 / 2).astype(np.float32)               # warm corners (lens / housing)
        self.gain = 1.0 + float(rng.normal(0, 0.015))                    # radiometric gain error
        self.offset = float(rng.normal(0, 1.0))                          # deg C
        self.drift_phase = float(rng.uniform(0, 6.28))
        self.next_ffc = None
        self.ffc_until = 0.0
        self.last_frame = None
        self.gimbal = ServoGimbal(rng)
        self.rng = rng
        self.last_pose = None   # true camera pose used for the last frame (for evaluation)

    def render(self, cam_enu, yaw_deg, gimbal_cmd_deg, roll=0.0, pitch=0.0, t=None):
        t = time.time() if t is None else t
        if self.next_ffc is None:
            self.next_ffc = t + float(self.rng.uniform(60, 120))
        # shutter / flat-field correction: the camera repeats the last frame for ~0.4 s
        if t >= self.next_ffc:
            self.ffc_until = t + 0.4
            self.next_ffc = t + float(self.rng.uniform(70, 130))
        if t < self.ffc_until and self.last_frame is not None:
            return self.last_frame.copy()

        g_pitch, d_yaw = self.gimbal.update(gimbal_cmd_deg, pitch, t)
        R = cam_to_enu_matrix(yaw_deg + d_yaw, g_pitch, roll + self.gimbal.bias_roll, 0.0)
        self.last_pose = (tuple(float(v) for v in cam_enu), yaw_deg + d_yaw, g_pitch, roll + self.gimbal.bias_roll)
        rays = pixel_rays_enu(self.w, self.h, self.hfov, R)
        cam = np.asarray(cam_enu, float)
        if self.terrain is not None:
            e, n, gu, valid, rng_m = self.terrain.intersect(cam, rays)
        else:
            e, n, valid, rng_m = ground_intersect(cam, rays)
            gu = np.zeros_like(e)

        f = self.fire
        # ambient
        ax = ((e - self.amb_e0) / self.amb_res - 0.5).astype(np.float32)
        ay = ((n - self.amb_n0) / self.amb_res - 0.5).astype(np.float32)
        amb = cv2.remap(self.ambient, ax, ay, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        # fire excess temperature (grid rows go north)
        fx = ((e - f.e0) / f.cell - 0.5).astype(np.float32)
        fy = ((n - f.n0) / f.cell - 0.5).astype(np.float32)
        exc = cv2.remap(f.temp, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        dx = np.mod(e / 0.5, 512).astype(np.float32)
        dy = np.mod(n / 0.5, 512).astype(np.float32)
        det = cv2.remap(self.detail, dx, dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        surf = amb + exc * det

        # smoke plume between the camera and the ground: sample the plume at 3 heights along each ray
        od = np.zeros(e.shape, np.float32)
        tsm = np.zeros(e.shape, np.float32)
        smoke = getattr(f, "smoke", None)
        if smoke is not None and smoke.max() > 1e-3:
            dz = np.maximum(-rays[..., 2], 0.05)
            for hgt in (8.0, 25.0, 50.0):
                # horizontal position where the ray is hgt metres above the ground hit point
                s = hgt / dz
                pe = e - rays[..., 0] * s
                pn = n - rays[..., 1] * s
                px = ((pe - f.e0) / f.cell - 0.5).astype(np.float32)
                py = ((pn - f.n0) / f.cell - 0.5).astype(np.float32)
                dens = cv2.remap(smoke, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                dens *= math.exp(-hgt / 60.0)
                layer = 0.035 * dens * np.minimum(1 / dz, 6.0)        # LWIR optical depth per layer
                od += layer
                tsm += layer * (6 + 22 * np.clip(dens, 0, 1))      # smoke a few m downwind: only ~5-30 C warmer
            tsm = np.where(od > 1e-4, tsm / np.maximum(od, 1e-4), 0)
        tau_s = np.exp(-od)
        surf = surf * tau_s + (amb + tsm) * (1 - tau_s)

        # atmosphere: LWIR transmission over slant range (humid summer air)
        tau = np.exp(-rng_m / 6000.0)
        t_atm = 28.0
        obs = surf * tau + t_atm * (1 - tau)
        obs = np.where(valid, obs, -25.0 + 15 * np.clip(rays[..., 2] * 3, 0, 1))  # sky

        # optics + sensor
        obs = cv2.GaussianBlur(obs.astype(np.float32), (0, 0), 0.7)
        drift = 0.5 * math.sin(t / 240.0 + self.drift_phase)
        obs = obs * self.gain + self.offset + drift + self.vignette
        obs += self.fpn + self.rng.normal(0, 0.05, obs.shape).astype(np.float32)
        out = np.clip(obs, -20, self.max_t).astype(np.float32)
        self.last_frame = out
        return out
