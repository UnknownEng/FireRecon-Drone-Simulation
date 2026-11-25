"""Mission data products saved on the Pi's SD card (missions/<timestamp>/)."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2


def _ring_lonlat(poly):
    ring = [[p[1], p[0]] for p in poly]
    if ring and ring[0] != ring[-1]:
        ring.append(ring[0])
    return ring


class MissionRecorder:
    def __init__(self, root: Path):
        self.dir = root / time.strftime("%Y%m%d_%H%M%S")
        (self.dir / "snapshots").mkdir(parents=True, exist_ok=True)
        self.track = []
        self.series = []
        self.events = []
        self.snap_i = 0

    def event(self, text, tel=None):
        e = {"t": time.strftime("%H:%M:%S"), "text": text}
        if tel:
            e.update(lat=round(tel["lat"], 7), lon=round(tel["lon"], 7), alt=round(tel["rel_alt"], 1))
        self.events.append(e)
        return e

    def log_track(self, tel, phase):
        self.track.append([time.time(), tel["lat"], tel["lon"], tel["rel_alt"], tel["yaw"], phase])

    def log_stats(self, stats):
        self.series.append(stats)

    def snapshot(self, name, img):
        self.snap_i += 1
        p = self.dir / "snapshots" / f"{self.snap_i:03d}_{name}.jpg"
        cv2.imwrite(str(p), img)
        return p.name

    def write(self, summary: dict, geo: dict, fused_map=None):
        d = self.dir
        (d / "report.json").write_text(json.dumps({"summary": summary, "geo": geo, "events": self.events}, indent=2))
        feats = []
        for i, p in enumerate(geo.get("perimeter", [])):
            feats.append({"type": "Feature", "properties": {"kind": "fire_perimeter", "index": i,
                                                            "area_m2": summary.get("area_m2")},
                          "geometry": {"type": "Polygon", "coordinates": [_ring_lonlat(p)]}})
        for p in geo.get("active", []):
            feats.append({"type": "Feature", "properties": {"kind": "active_flame_front"},
                          "geometry": {"type": "Polygon", "coordinates": [_ring_lonlat(p)]}})
        for k, p in geo.get("projection", {}).items():
            feats.append({"type": "Feature", "properties": {"kind": f"projected_perimeter_{k}"},
                          "geometry": {"type": "Polygon", "coordinates": [_ring_lonlat(p)]}})
        for h in summary.get("hotspots", []):
            feats.append({"type": "Feature", "properties": {"kind": "hotspot", "temp_c": h["temp_c"]},
                          "geometry": {"type": "Point", "coordinates": [h["lon"], h["lat"]]}})
        feats.append({"type": "Feature", "properties": {"kind": "flight_track"},
                      "geometry": {"type": "LineString", "coordinates": [[t[2], t[1], t[3]] for t in self.track]}})
        (d / "fire.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
        (d / "fire.kml").write_text(self._kml(summary, geo))
        with open(d / "timeseries.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "area_m2", "perimeter_m", "active_front_m2", "max_temp_c", "frp_mw",
                        "head_ros_m_min", "spread_dir_deg", "growth_m2_min"])
            for s in self.series:
                w.writerow([s["time_s"], s["area_m2"], s["perimeter_m"], s["active_front_area_m2"], s["max_temp_c"],
                            s["frp_mw"], s["head_ros_m_per_min"], s["spread_dir_deg"], s["growth_m2_per_min"]])
        with open(d / "flight_track.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["unix_time", "lat", "lon", "rel_alt_m", "yaw_deg", "phase"])
            w.writerows(self.track)
        if fused_map is not None:
            cv2.imwrite(str(d / "fused_thermal_map.png"), fused_map)
        return d

    @staticmethod
    def _kml(summary, geo):
        def poly(name, p, col):
            coords = " ".join(f"{lon},{lat},0" for lon, lat in _ring_lonlat(p))
            return (f"<Placemark><name>{name}</name><Style><LineStyle><color>{col}</color><width>3</width>"
                    f"</LineStyle><PolyStyle><color>40{col[2:]}</color></PolyStyle></Style><Polygon><outerBoundaryIs>"
                    f"<LinearRing><coordinates>{coords}</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>")
        parts = [poly("Fire perimeter", p, "ff0000ff") for p in geo.get("perimeter", [])]
        parts += [poly("Active flame front", p, "ff00a5ff") for p in geo.get("active", [])]
        parts += [poly(f"Projected {k}", p, "ff00ffff") for k, p in geo.get("projection", {}).items()]
        for h in summary.get("hotspots", []):
            parts.append(f"<Placemark><name>{h['temp_c']:.0f} C</name><Point><coordinates>{h['lon']},{h['lat']},0"
                         f"</coordinates></Point></Placemark>")
        desc = "&lt;br/&gt;".join(f"{k}: {v}" for k, v in summary.items() if not isinstance(v, (list, dict)))
        return ('<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
                f"<name>Fire recon {time.strftime('%Y-%m-%d %H:%M')}</name><description>{desc}</description>"
                + "".join(parts) + "</Document></kml>")
