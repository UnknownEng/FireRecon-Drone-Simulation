"""Builds the real-world scene around home + fire from free data (cached in data/)."""
from __future__ import annotations

import hashlib
import json
import time

import cv2
import numpy as np

from common.geo import LocalFrame
from common.geodata import CACHE, LandCover, osm_buildings
from common.terrain import TerrainGrid
from world.tree_glb import build_trees_glb


class Scene:
    def __init__(self, cfg: dict, frame: LocalFrame, margin_m=550.0):
        t0 = time.time()
        self.frame = frame
        ig = cfg["fire"]["ignition"]
        fe, fn = frame.to_enu(ig["lat"], ig["lon"])
        fe, fn = float(fe), float(fn)
        self.center = (fe / 2, fn / 2)
        e_lo, e_hi = min(0.0, fe) - margin_m, max(0.0, fe) + margin_m
        n_lo, n_hi = min(0.0, fn) - margin_m, max(0.0, fn) + margin_m
        s, w = frame.to_ll(e_lo, n_lo)
        n, e = frame.to_ll(e_hi, n_hi)
        self.bbox = (float(s), float(w), float(n), float(e))
        print("[scene] terrain (AWS Terrain Tiles) ...")
        self.terrain = TerrainGrid.from_dem(frame, self.center, 4000.0, 4.0)
        print("[scene] land cover from satellite imagery ...")
        self.lc = LandCover(*self.bbox, z=17)
        print("[scene] OpenStreetMap buildings ...")
        self.buildings = []
        for b in osm_buildings(*self.bbox):
            p = np.array(b["pts"])
            be, bn = frame.to_enu(p[:, 0], p[:, 1])
            base = float(self.terrain.height(be, bn).min()) + frame.alt0
            self.buildings.append({"pts": b["pts"], "base": round(base, 2), "h": b["h"]})
        key = hashlib.md5(json.dumps([self.bbox, frame.lat0, frame.lon0]).encode()).hexdigest()[:10]
        glb_path = CACHE / f"trees_{key}.glb"
        lat, lon = self.lc.tree_points(LocalFrame(*frame.to_ll(*self.center)))
        te, tn = frame.to_enu(lat, lon)
        # no trees on top of buildings
        if self.buildings:
            keep = np.ones(len(te), bool)
            mask, (gx0, gy0, res) = self.building_mask()
            ci = ((te - gx0) / res).astype(int)
            ri = ((tn - gy0) / res).astype(int)
            ok = (ci >= 0) & (ci < mask.shape[1]) & (ri >= 0) & (ri < mask.shape[0])
            keep[ok] = mask[ri[ok], ci[ok]] == 0
            te, tn = te[keep], tn[keep]
        tu = self.terrain.height(te, tn)
        self.n_trees = len(te)
        if not glb_path.exists():
            glb_path.write_bytes(build_trees_glb(np.column_stack([te, tn, tu])))
        self.trees_glb = glb_path.read_bytes()
        self.ground_home = frame.alt0
        print(f"[scene] ready: {self.n_trees} trees, {len(self.buildings)} buildings ({time.time() - t0:.0f}s)")

    def building_mask(self, res=1.0):
        e_lo, n_lo = self.frame.to_enu(self.bbox[0], self.bbox[1])
        e_hi, n_hi = self.frame.to_enu(self.bbox[2], self.bbox[3])
        w, h = int((e_hi - e_lo) / res) + 1, int((n_hi - n_lo) / res) + 1
        m = np.zeros((h, w), np.uint8)
        for b in self.buildings:
            p = np.array(b["pts"])
            be, bn = self.frame.to_enu(p[:, 0], p[:, 1])
            pts = np.column_stack([(be - e_lo) / res, (bn - n_lo) / res]).astype(np.int32)
            cv2.fillPoly(m, [pts], 1)
        return m, (float(e_lo), float(n_lo), res)

    def fuel_and_cover(self, ee, nn):
        """Fuel load (0..1.2) and land-cover layers on an ENU grid."""
        lat, lon = self.frame.to_ll(ee, nn)
        canopy = self.lc.sample("canopy", lat, lon)
        grass = self.lc.sample("grass", lat, lon)
        dry = self.lc.sample("dry", lat, lon)
        paved = self.lc.sample("paved", lat, lon)
        canopy = cv2.GaussianBlur(canopy, (0, 0), 1.0)
        fuel = 0.15 + 0.55 * grass + 0.75 * dry + 0.85 * canopy
        fuel = np.where(paved > 0.5, 0.0, fuel)
        if self.buildings:
            mask, (gx0, gy0, res) = self.building_mask()
            ci = ((ee - gx0) / res).astype(int)
            ri = ((nn - gy0) / res).astype(int)
            ok = (ci >= 0) & (ci < mask.shape[1]) & (ri >= 0) & (ri < mask.shape[0])
            b = np.zeros(ee.shape, bool)
            b[ok] = mask[ri[ok], ci[ok]] > 0
            fuel[b] = 0.0
        return np.clip(fuel, 0, 1.2).astype(np.float32), {"canopy": canopy, "paved": paved, "dry": dry, "grass": grass}

    def client_json(self):
        return {"ground_home": self.ground_home, "buildings": self.buildings, "n_trees": self.n_trees,
                "trees_origin": [self.frame.lat0, self.frame.lon0, self.frame.alt0]}
