"""Fire-recon mission brain -- runs on the Raspberry Pi 5 companion computer.

Mission: take off from wherever the drone is -> fly to the reported fire location ->
detect the fire with the thermal camera -> orbit it while mapping the perimeter in GPS
coordinates and measuring spread rate -> RTL and land -> write the report.
The composited video (Pi cam + thermal PiP + OSD with results) goes to the analog VTX.

Simulation:   python -m brain.main --sim
Real (Pi 5):  python -m brain.main --fc /dev/ttyAMA0 --baud 921600 --thermal uvc --rgb picam --vtx-display
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brain.cameras import SimRGB, SimThermal, fire_colour_mask  # noqa: E402
from brain.fire_map import FireMapper  # noqa: E402
from brain.mav import FlightController  # noqa: E402
from brain.osd import compose, thermal_vis  # noqa: E402
from brain.report import MissionRecorder  # noqa: E402
from common.geo import LocalFrame, bearing_deg, haversine_m  # noqa: E402


class Brain:
    def __init__(self, args):
        self.cfg = json.loads((ROOT / "config.json").read_text())
        self.args = args
        self.mc = self.cfg["mission"]
        self.cams = self.cfg["cameras"]
        self.world = self.cfg["links"]["world_http"]
        self.phase = "BOOT"
        self.gimbal = -20.0
        self.log_lines = []
        self.alert = None
        self.stats = None
        self.geo = None
        self.fire_ll = None
        self.fire_fix_range = 1e9
        self.detection = None
        self.last_temp = None
        self.last_rgb = None
        self.last_vtx = None
        self.rec = MissionRecorder(ROOT / "missions")
        self.fc = FlightController(args.fc or self.cfg["links"]["brain_mavlink"], args.baud, log=self.log)
        if args.sim:
            self.thermal = SimThermal(self.world)
            self.rgb = SimRGB(self.world)
        else:
            from brain import cameras as C
            self.thermal = C.UVCThermal() if args.thermal == "uvc" else C.MLX90640Thermal()
            self.rgb = C.PiCamera(self.cams["rgb"]["width"], self.cams["rgb"]["height"]) if args.rgb == "picam" else None
        self.mapper = None
        self.frame = None
        self.stop = False

    # ------------------------------------------------------------------ utils
    def log(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(f"[brain] {line}", flush=True)
        self.log_lines = (self.log_lines + [line])[-10:]

    def set_phase(self, p):
        self.phase = p
        tel = self.fc.t
        self.rec.event(f"phase {p}", tel if tel["lat"] else None)
        self.log(f"=== {p} ===")
        try:
            self.fc.statustext(f"PI: {p}")
        except Exception:
            pass

    def post(self, path, obj=None, data=None, ctype="application/json"):
        if not self.args.sim:
            return
        try:
            body = data if data is not None else json.dumps(obj).encode()
            req = urllib.request.Request(self.world + path, data=body, headers={"Content-Type": ctype})
            urllib.request.urlopen(req, timeout=2).read()
        except Exception:
            pass

    def ground_rel(self, lat, lon):
        """DEM ground height relative to home (m), 0 without a DEM."""
        if self.mapper is None or self.mapper.terrain is None:
            return 0.0
        e, n = self.frame.to_enu(lat, lon)
        return float(self.mapper.terrain.height(np.array([float(e)]), np.array([float(n)]))[0])

    def set_gimbal(self, pitch):
        """Tilt the camera: command the servo mount on the flight controller (MAVLink mount control)."""
        pitch = float(max(-90.0, min(10.0, pitch)))
        if abs(pitch - getattr(self, "_gimbal_sent", 1e9)) > 0.5 or time.time() - getattr(self, "_gimbal_t", 0) > 2:
            try:
                self.fc.gimbal_pitch(pitch)
            except Exception:
                pass
            self._gimbal_sent, self._gimbal_t = pitch, time.time()
        self.gimbal = pitch

    def home_dist(self):
        h = self.fc.t["home"]
        if not h:
            return None
        return haversine_m(h[0], h[1], self.fc.t["lat"], self.fc.t["lon"])

    # ------------------------------------------------------------------ sensor / VTX thread
    def sensor_loop(self):
        period = 1.0 / self.cams["thermal"]["fps"]
        last_an, last_status, last_track = 0, 0, 0
        thr = self.cams["fire_threshold_c"]
        while not self.stop:
            t0 = time.time()
            try:
                tel = dict(self.fc.t)
                gimbal = self.gimbal
                temp = self.thermal.read(gimbal)
                if temp is not None:   # georeference with the pose at the frame's capture time
                    tel = self.fc.pose_at(getattr(self.thermal, "last_time", None))
                rgb = self.rgb.read() if self.rgb else None
                self.last_temp, self.last_rgb = temp, rgb
                airborne = tel["armed"] and tel["rel_alt"] > 3
                if temp is not None and airborne and self.mapper is not None:
                    det = FireMapper.detect_in_frame(temp, thr)
                    if det and self.phase in ("TRANSIT", "SEARCH", "SURVEY"):
                        (u, v), npx, tmax = det
                        ll = self.mapper.pixel_to_ll(u, v, tel, gimbal, temp.shape[1], temp.shape[0])
                        _, rgb_px = fire_colour_mask(rgb)
                        self.detection = {"lat": ll[0] if ll else None, "lon": ll[1] if ll else None,
                                          "pixels": npx, "max_temp_c": round(tmax, 0),
                                          "rgb_confirm": rgb_px > 40, "t": time.time()}
                        fix = getattr(self.mapper, "last_fix", {}) if ll else {}
                        if ll and self.fire_ll is not None and self.phase != "SURVEY" \
                                and fix.get("range_m", 1e9) < 0.8 * self.fire_fix_range:
                            # closer, steeper sightings locate the fire better: keep refining while approaching
                            moved = haversine_m(*self.fire_ll, *ll)
                            self.fire_ll, self.fire_fix_range = ll, fix["range_m"]
                            if moved > 15:
                                self.log(f"fire position refined by {moved:.0f} m (range {fix['range_m']:.0f} m)")
                        if self.fire_ll is None and ll:
                            self.fire_ll = ll
                            self.fire_fix_range = fix.get("range_m", 1e9)
                            self.alert = "FIRE DETECTED"
                            self.log(f"FIRE DETECTED  {ll[0]:.6f},{ll[1]:.6f}  Tmax {tmax:.0f}C  "
                                     f"RGB confirm: {'YES' if rgb_px > 40 else 'no'}")
                            self.rec.event(f"fire detected Tmax {tmax:.0f}C at {ll[0]:.6f},{ll[1]:.6f}", tel)
                            self.rec.snapshot("detection_thermal", thermal_vis(temp, thr, 512, 384)[0])
                            if rgb is not None:
                                self.rec.snapshot("detection_rgb", rgb)
                    if self.phase == "SURVEY":   # map only from the survey orbit (approach views are shallow / uncalibrated)
                        self.mapper.ingest(temp, tel, gimbal)
                    if time.time() - last_an > 3 and self.phase in ("SURVEY",):
                        res = self.mapper.analyse()
                        if res:
                            self.stats, self.geo = res["stats"], res["geo"]
                            self.stats["threat_to_home"] = self.mapper.threat_to(
                                *(tel["home"][:2] if tel["home"] else (0, 0)), self.stats)
                            self.rec.log_stats(self.stats)
                        last_an = time.time()
                if time.time() - last_track > 1 and tel["lat"]:
                    self.rec.log_track(tel, self.phase)
                    last_track = time.time()
                if self.alert and self.detection and time.time() - self.detection["t"] > 6:
                    self.alert = None
                vtx = compose(rgb, temp, tel, self.phase, gimbal, self.stats, self.geo, self.frame, self.cams,
                              self.home_dist(), thr, self.alert, self.mapper.terrain if self.mapper else None)
                self.last_vtx = vtx
                self.output_vtx(vtx)
                if time.time() - last_status > 0.5:
                    self.post("/brain/status", {
                        "phase": self.phase, "gimbal_pitch": gimbal, "detection": self.detection,
                        "perimeter": self.geo, "stats": self.stats, "log": self.log_lines,
                        "target": self.fire_ll})
                    self.fc.heartbeat()
                    last_status = time.time()
            except Exception as e:
                self.log(f"sensor loop error: {e}")
                traceback.print_exc()
                time.sleep(1)
            time.sleep(max(0.0, period - (time.time() - t0)))

    def output_vtx(self, img):
        if self.args.sim:
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                self.post("/vtx/frame", data=jpg.tobytes(), ctype="image/jpeg")
        elif self.args.vtx_display:
            # Pi 5 composite / HDMI->AV converter -> analog VTX
            cv2.namedWindow("vtx", cv2.WND_PROP_FULLSCREEN)
            cv2.setWindowProperty("vtx", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            cv2.imshow("vtx", img)
            cv2.waitKey(1)

    # ------------------------------------------------------------------ mission
    def fly_to(self, lat, lon, alt, arrive_m, yaw_to=True, on_tick=None, timeout=600):
        t0 = time.time()
        while time.time() - t0 < timeout:
            tel = self.fc.t
            d = haversine_m(tel["lat"], tel["lon"], lat, lon)
            yaw = bearing_deg(tel["lat"], tel["lon"], lat, lon) if (yaw_to and d > 8) else None
            self.fc.goto(lat, lon, alt, yaw)
            if d < arrive_m and abs(tel["rel_alt"] - alt) < 5:
                return True
            if on_tick and on_tick(d):
                return True
            if self.battery_low():
                return False
            time.sleep(0.5)
        return False

    def battery_low(self):
        b = self.fc.t["batt_pct"]
        if 0 <= b < self.mc["rtl_battery_pct"]:
            if self.alert != "LOW BATTERY - RTL":
                self.log(f"battery {b}% < {self.mc['rtl_battery_pct']}% -> abort")
            self.alert = "LOW BATTERY - RTL"
            return True
        return False

    def orbit(self, laps, alt, speed, max_minutes, center_fn, radius_fn, on_lap=None):
        acc, last_phi, lap_done = 0.0, None, 0
        t0 = time.time()
        while time.time() - t0 < max_minutes * 60:
            tel = self.fc.t
            clat, clon = center_fn()
            R = radius_fn()
            ce, cn = self.frame.to_enu(clat, clon)
            e, n = self.frame.to_enu(tel["lat"], tel["lon"])
            phi = math.atan2(float(n - cn), float(e - ce))
            if last_phi is not None:
                acc += (phi - last_phi + math.pi) % (2 * math.pi) - math.pi
            last_phi = phi
            if int(abs(acc) / (2 * math.pi)) > lap_done:
                lap_done += 1
                self.log(f"orbit lap {lap_done}/{laps} complete")
                if on_lap:
                    on_lap(lap_done)
                if lap_done >= laps:
                    return True
            dist_c = math.hypot(float(e - ce), float(n - cn))
            dh = self.ground_rel(clat, clon)                 # fire ground vs home
            alt_cmd = alt + dh                                # hold the survey height above the fire's ground
            lead = min(0.6, speed * 2.0 / R)
            pt = phi + lead
            te, tn = ce + R * math.cos(pt), cn + R * math.sin(pt)
            tlat, tlon = self.frame.to_ll(te, tn)
            ve, vn = -speed * math.sin(phi), speed * math.cos(phi)
            if abs(dist_c - R) > 25:  # still converging onto the circle: no feed-forward
                vel = None
            else:
                vel = (vn, ve)
            yaw = math.degrees(math.atan2(float(ce - e), float(cn - n))) % 360
            self.fc.goto(float(tlat), float(tlon), alt_cmd, yaw, vel)
            self.set_gimbal(-math.degrees(math.atan2(self.fc.t["rel_alt"] - dh, max(dist_c, 10))))
            if self.battery_low():
                return False
            time.sleep(0.25)
        self.log("survey time limit reached")
        return False

    def run(self):
        threading.Thread(target=self.sensor_loop, daemon=True).start()
        self.set_phase("CONNECT")
        self.fc.connect()
        self.set_phase("PREFLIGHT")
        t0 = time.time()
        while not (self.fc.t["ekf_ok"] and self.fc.t["gps_fix"] >= 3 and self.fc.t["home"]):
            if time.time() - t0 > 5 and int(time.time() - t0) % 10 == 0:
                self.log(f"waiting GPS/EKF: fix={self.fc.t['gps_fix']} sats={self.fc.t['sats']} "
                         f"ekf={self.fc.t['ekf_ok']} home={'yes' if self.fc.t['home'] else 'no'}")
            if not self.fc.t["home"]:
                self.fc._cmd(512, 242, wait=False)  # MAV_CMD_REQUEST_MESSAGE HOME_POSITION
            time.sleep(1)
        home = self.fc.t["home"]
        self.frame = LocalFrame(home[0], home[1], home[2])
        rep = self.mc["reported_location"]
        terrain = None
        try:  # DEM for the operating area (on the real Pi: pre-cached before the flight)
            from common.terrain import TerrainGrid
            re_, rn_ = self.frame.to_enu(rep["lat"], rep["lon"])
            # SRTM-class 30 m DEM, as you would pre-load on the Pi's SD card
            terrain = TerrainGrid.from_dem(self.frame, (float(re_) / 2, float(rn_) / 2), 4000.0, 30.0)
            self.log("terrain model loaded (30 m DEM)")
        except Exception as e:
            self.log(f"no DEM ({e}) -> flat-ground georeferencing")
        self.mapper = FireMapper(self.frame, (rep["lat"], rep["lon"]), self.cams["thermal"],
                                 self.cams["fire_threshold_c"], terrain=terrain)
        d = haversine_m(home[0], home[1], rep["lat"], rep["lon"])
        self.log(f"home {home[0]:.6f},{home[1]:.6f}  fire report {rep['lat']:.6f},{rep['lon']:.6f} "
                 f"({d:.0f} m, brg {bearing_deg(home[0], home[1], rep['lat'], rep['lon']):.0f})")
        for k, v in (("WPNAV_SPEED", self.mc["cruise_speed_ms"] * 100), ("RTL_ALT", 5000),
                     ("FENCE_ENABLE", 0), ("WPNAV_SPEED_UP", 400), ("WPNAV_ACCEL", 300), ("RTL_SPEED", 1200)):
            self.fc.set_param(k, v)

        # ---- takeoff
        self.set_phase("TAKEOFF")
        if not self.fc.set_mode("GUIDED"):
            raise RuntimeError("could not enter GUIDED")
        if not self.fc.arm():
            raise RuntimeError("arming failed: " + " | ".join(self.fc.texts[-3:]))
        self.log("armed")
        self.fc.takeoff(self.mc["takeoff_alt_m"])
        while self.fc.t["rel_alt"] < self.mc["takeoff_alt_m"] * 0.9:
            time.sleep(0.3)

        # ---- transit to the reported location, looking ahead/down for the fire
        self.set_phase("TRANSIT")
        self.set_gimbal(-30.0)
        # clear the highest ground along the route (DEM) by the cruise height
        path_dh = max(self.ground_rel(home[0] + (rep["lat"] - home[0]) * k / 20, home[1] + (rep["lon"] - home[1]) * k / 20)
                      for k in range(21))
        cruise_alt = self.mc["cruise_alt_m"] + max(0.0, path_dh)
        self.fc.set_speed(self.mc["cruise_speed_ms"])

        def near_fire(_d):
            if self.fire_ll:
                df = haversine_m(self.fc.t["lat"], self.fc.t["lon"], *self.fire_ll)
                hf = self.fc.t["rel_alt"] - self.ground_rel(*self.fire_ll)
                self.set_gimbal(-max(20.0, min(70.0, math.degrees(math.atan2(hf, max(df, 1))))))
                # start the survey only on a confirmed (close, steep) fix of the fire position
                return df < self.mc["survey_min_radius_m"] + 30 and self.fire_fix_range < 400
            return False

        ok = self.fly_to(rep["lat"], rep["lon"], cruise_alt, 15, on_tick=near_fire)
        if not ok and not self.fire_ll:
            self.return_home("transit aborted")
            return

        # ---- search pattern if the thermal camera hasn't seen it yet
        if not self.fire_ll:
            self.set_phase("SEARCH")
            for r in (60, 120, 180):
                self.orbit(1, self.mc["cruise_alt_m"], self.mc["survey_speed_ms"], 3,
                           lambda: (rep["lat"], rep["lon"]), lambda r=r: r)
                if self.fire_ll:
                    break
            if not self.fire_ll:
                self.log("no fire found at reported location")
                self.return_home("nothing found")
                return

        # ---- survey orbit around the fire
        self.set_phase("SURVEY")
        self.fc.set_speed(self.mc["survey_speed_ms"])

        def center():
            if self.stats:
                return tuple(self.stats["centroid"])
            return self.fire_ll

        def radius():
            r = self.mc["survey_min_radius_m"]
            if self.stats:
                eq = math.sqrt(self.stats["area_m2"] / math.pi)
                r = max(r, 1.6 * eq + 40)
            return r

        def on_lap(n):
            self.rec.snapshot(f"lap{n}_vtx", self.last_vtx)
            if self.last_temp is not None:
                self.rec.snapshot(f"lap{n}_thermal", thermal_vis(self.last_temp, 150, 512, 384)[0])
            if n == 1:
                self.log("full fire mapped -> starting rate-of-spread measurement")
                self.mapper.reset_rates()

        self.orbit(self.mc["survey_laps"], self.mc["survey_alt_m"], self.mc["survey_speed_ms"],
                   self.mc["max_survey_minutes"], center, radius, on_lap)
        self.return_home("survey complete")

    def return_home(self, why):
        self.log(f"returning home: {why}")
        self.set_phase("RTL")
        self.set_gimbal(-20.0)
        self.fc.set_mode("RTL")
        while self.fc.t["armed"]:
            if self.fc.t["mode"] == "LAND" and self.phase != "LANDING":
                self.set_phase("LANDING")
            time.sleep(0.5)
        self.set_phase("LANDED")
        self.finish(why)

    def finish(self, why):
        self.set_phase("REPORT")
        summary = dict(self.stats or {})
        summary.update({
            "result": why,
            "fire_detected": bool(self.fire_ll),
            "first_detection": self.detection,
            "reported_location": self.mc["reported_location"],
            "home": self.fc.t["home"],
            "mission_start": self.rec.events[0]["t"] if self.rec.events else None,
            "mission_end": time.strftime("%H:%M:%S"),
            "battery_end_pct": self.fc.t["batt_pct"],
            "thermal_camera": self.cams["thermal"]["model"],
            "rgb_camera": self.cams["rgb"]["model"],
        })
        out = self.rec.write(summary, self.geo or {}, self.mapper.colour_map_png() if self.mapper else None)
        summary["files"] = f"/missions/{out.name}/"
        self.post("/brain/report", {"summary": summary, "geo": self.geo, "events": self.rec.events[-40:]})
        self.log(f"report saved: {out}")
        self.set_phase("COMPLETE")
        self.alert = None
        while True:  # keep the VTX/OSD alive showing results
            time.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="use simulator camera drivers + VTX bridge")
    ap.add_argument("--fc", default=None, help="MAVLink URL, e.g. /dev/ttyAMA0 or tcp:127.0.0.1:5760")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--thermal", choices=["uvc", "mlx90640"], default="uvc")
    ap.add_argument("--rgb", choices=["picam", "none"], default="picam")
    ap.add_argument("--vtx-display", action="store_true", help="show OSD video fullscreen (to composite/VTX)")
    args = ap.parse_args()
    b = Brain(args)
    try:
        b.run()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        b.log(f"MISSION ERROR: {e}")
        traceback.print_exc()
        try:
            b.fc.set_mode("RTL")
        except Exception:
            pass
        time.sleep(3)


if __name__ == "__main__":
    main()
