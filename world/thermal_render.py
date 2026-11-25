"""Radiometric LWIR camera simulator (e.g. InfiRay P2 Pro / Topdon TC001 class sensor).

Ray-casts every sensor pixel onto the ground, samples the true surface temperature
(ambient land-surface temperature + fire excess temperature), then applies
atmospheric transmission, optics blur (PSF), fixed-pattern + temporal noise (NETD)
and the sensor's measurement range. Output: float32 degrees Celsius, HxW.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from common.geo import cam_to_enu_matrix, ground_intersect, pixel_rays_enu
from world.fire_model import FireModel, _fbm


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
        self.fpn = rng.normal(0, 0.25, (self.h, self.w)).astype(np.float32)
        self.rng = rng

    def render(self, cam_enu, yaw_deg, gimbal_pitch_deg, roll=0.0, pitch=0.0):
        R = cam_to_enu_matrix(yaw_deg, gimbal_pitch_deg, roll, pitch)
        rays = pixel_rays_enu(self.w, self.h, self.hfov, R)
        if self.terrain is not None:
            e, n, _, valid, rng_m = self.terrain.intersect(np.asarray(cam_enu, float), rays)
        else:
            e, n, valid, rng_m = ground_intersect(np.asarray(cam_enu, float), rays)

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

        # atmosphere: LWIR transmission over slant range (humid summer air)
        tau = np.exp(-rng_m / 6000.0)
        t_atm = 28.0
        obs = surf * tau + t_atm * (1 - tau)
        obs = np.where(valid, obs, -25.0 + 15 * np.clip(rays[..., 2] * 3, 0, 1))  # sky

        # optics + sensor
        obs = cv2.GaussianBlur(obs.astype(np.float32), (0, 0), 0.7)
        obs += self.fpn + self.rng.normal(0, 0.06, obs.shape).astype(np.float32)
        return np.clip(obs, -20, self.max_t).astype(np.float32)
