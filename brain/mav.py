"""MAVLink link between the Raspberry Pi 5 (companion computer) and the H743 flight controller.

Same code for simulation (tcp:127.0.0.1:5760 -> ArduPilot SITL) and real hardware
(e.g. /dev/ttyAMA0 @ 921600 wired to a TELEM UART with SERIALx_PROTOCOL=2).
"""
from __future__ import annotations

import bisect
import math
import os
import threading
import time
from collections import deque

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil  # noqa: E402

M = mavutil.mavlink


class FlightController:
    def __init__(self, url: str, baud: int = 921600, log=print):
        self.url, self.baud, self.log = url, baud, log
        self.m = None
        self.lock = threading.Lock()
        self.t = dict(lat=0.0, lon=0.0, alt=0.0, rel_alt=0.0, yaw=0.0, roll=0.0, pitch=0.0,
                      gs=0.0, vz=0.0, batt_pct=-1, volt=0.0, mode="", armed=False,
                      gps_fix=0, sats=0, home=None, ekf_ok=False, landed_state=0)
        self.texts = []
        self._ack = {}
        self.hist = deque(maxlen=400)   # (time, lat, lon, rel_alt, roll, pitch, yaw) for frame-time interpolation

    def pose_at(self, t):
        """Vehicle pose interpolated at time t (camera frame timestamp): drone attitude changes fast in gusts, so
        pairing a frame with the latest telemetry instead would throw ground points metres off."""
        h = list(self.hist)
        if len(h) < 2 or t is None:
            return dict(self.t)
        ts = [x[0] for x in h]
        i = bisect.bisect_left(ts, t)
        if i <= 0 or i >= len(h):
            a = h[0] if i <= 0 else h[-1]
            if abs(a[0] - t) > 0.5:
                return dict(self.t)
            vals = a[1:]
        else:
            a, b = h[i - 1], h[i]
            w = (t - a[0]) / max(b[0] - a[0], 1e-6)
            vals = [a[k] + w * (b[k] - a[k]) for k in range(1, 6)]
            dy = (b[6] - a[6] + 180) % 360 - 180
            vals.append((a[6] + w * dy) % 360)
        out = dict(self.t)
        out.update(lat=vals[0], lon=vals[1], rel_alt=vals[2], roll=vals[3], pitch=vals[4], yaw=vals[5])
        return out

    # ---------------------------------------------------------------- link
    def connect(self, timeout=120):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                self.m = mavutil.mavlink_connection(self.url, baud=self.baud, source_system=1,
                                                    source_component=M.MAV_COMP_ID_ONBOARD_COMPUTER)
                hb = self.m.wait_heartbeat(timeout=10)
                if hb:
                    break
            except Exception as e:
                self.log(f"waiting for flight controller on {self.url} ({e})")
                time.sleep(2)
        else:
            raise TimeoutError("flight controller not found")
        self.log(f"FC connected: sys {self.m.target_system} ({self.url})")
        for stream, hz in ((M.MAV_DATA_STREAM_POSITION, 20), (M.MAV_DATA_STREAM_EXTRA1, 20),
                           (M.MAV_DATA_STREAM_EXTRA2, 10), (M.MAV_DATA_STREAM_EXTENDED_STATUS, 4),
                           (M.MAV_DATA_STREAM_EXTRA3, 2)):
            self.m.mav.request_data_stream_send(self.m.target_system, self.m.target_component, stream, hz, 1)
        threading.Thread(target=self._rx, daemon=True).start()

    def _rx(self):
        while True:
            try:
                msg = self.m.recv_match(blocking=True, timeout=1)
            except Exception as e:
                self.log(f"MAVLink rx error: {e}")
                time.sleep(0.5)
                continue
            if msg is None:
                continue
            t = msg.get_type()
            s = self.t
            if t == "GLOBAL_POSITION_INT":
                s["lat"], s["lon"] = msg.lat / 1e7, msg.lon / 1e7
                s["alt"], s["rel_alt"] = msg.alt / 1000, msg.relative_alt / 1000
                s["vz"] = -msg.vz / 100
            elif t == "ATTITUDE":
                s["roll"], s["pitch"] = math.degrees(msg.roll), math.degrees(msg.pitch)
                s["yaw"] = math.degrees(msg.yaw) % 360
                if s["lat"]:
                    self.hist.append((time.time(), s["lat"], s["lon"], s["rel_alt"], s["roll"], s["pitch"], s["yaw"]))
            elif t == "VFR_HUD":
                s["gs"] = msg.groundspeed
            elif t == "SYS_STATUS":
                s["batt_pct"], s["volt"] = msg.battery_remaining, msg.voltage_battery / 1000
            elif t == "GPS_RAW_INT":
                s["gps_fix"], s["sats"] = msg.fix_type, msg.satellites_visible
            elif t == "HOME_POSITION":
                s["home"] = (msg.latitude / 1e7, msg.longitude / 1e7, msg.altitude / 1000)
            elif t == "EKF_STATUS_REPORT":
                s["ekf_ok"] = bool(msg.flags & 0x10) and bool(msg.flags & 0x08)  # pos horiz abs + vert
            elif t == "EXTENDED_SYS_STATE":
                s["landed_state"] = msg.landed_state
            elif (t == "HEARTBEAT" and msg.get_srcSystem() == self.m.target_system
                  and msg.get_srcComponent() == M.MAV_COMP_ID_AUTOPILOT1):
                s["armed"] = bool(msg.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED)
                s["mode"] = mavutil.mode_string_v10(msg)
            elif t == "STATUSTEXT":
                self.texts = (self.texts + [msg.text])[-20:]
                self.log(f"FC: {msg.text}")
            elif t == "COMMAND_ACK":
                self._ack[msg.command] = msg.result

    # ---------------------------------------------------------------- commands
    def _cmd(self, cmd, *p, wait=True, timeout=3.0):
        p = list(p) + [0] * (7 - len(p))
        self._ack.pop(cmd, None)
        with self.lock:
            self.m.mav.command_long_send(self.m.target_system, self.m.target_component, cmd, 0, *p)
        if not wait:
            return None
        t0 = time.time()
        while time.time() - t0 < timeout:
            if cmd in self._ack:
                return self._ack[cmd]
            time.sleep(0.05)
        return None

    def set_param(self, name: str, value: float):
        with self.lock:
            self.m.mav.param_set_send(self.m.target_system, self.m.target_component,
                                      name.encode(), float(value), M.MAV_PARAM_TYPE_REAL32)

    def set_mode(self, mode: str, timeout=10):
        mid = self.m.mode_mapping()[mode]
        t0 = time.time()
        while time.time() - t0 < timeout:
            self._cmd(M.MAV_CMD_DO_SET_MODE, M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, mid, wait=False)
            time.sleep(0.5)
            if self.t["mode"] == mode:
                return True
        return False

    def arm(self, timeout=180):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.t["armed"]:
                return True
            if self.t["ekf_ok"] and self.t["gps_fix"] >= 3:
                self._cmd(M.MAV_CMD_COMPONENT_ARM_DISARM, 1, wait=True)
            time.sleep(2)
        return False

    def takeoff(self, alt_m):
        return self._cmd(M.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, float("nan"), 0, 0, alt_m)

    def set_speed(self, ms):
        self._cmd(M.MAV_CMD_DO_CHANGE_SPEED, 1, ms, -1, wait=False)

    def goto(self, lat, lon, rel_alt, yaw_deg=None, vel_ne=None):
        """GUIDED position target (+ optional yaw and velocity feed-forward)."""
        mask = (M.POSITION_TARGET_TYPEMASK_AX_IGNORE | M.POSITION_TARGET_TYPEMASK_AY_IGNORE |
                M.POSITION_TARGET_TYPEMASK_AZ_IGNORE | M.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE)
        vn = ve = 0.0
        if vel_ne is None:
            mask |= (M.POSITION_TARGET_TYPEMASK_VX_IGNORE | M.POSITION_TARGET_TYPEMASK_VY_IGNORE |
                     M.POSITION_TARGET_TYPEMASK_VZ_IGNORE)
        else:
            vn, ve = vel_ne
        if yaw_deg is None:
            mask |= M.POSITION_TARGET_TYPEMASK_YAW_IGNORE
            yaw = 0.0
        else:
            yaw = math.radians(yaw_deg)
        with self.lock:
            self.m.mav.set_position_target_global_int_send(
                0, self.m.target_system, self.m.target_component,
                M.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, mask,
                int(lat * 1e7), int(lon * 1e7), rel_alt, vn, ve, 0, 0, 0, 0, yaw, 0)

    def gimbal_pitch(self, pitch_deg):
        """Tilt the camera gimbal (MAVLink mount, e.g. servo gimbal on the H743 MNT1_TYPE=1)."""
        self._cmd(M.MAV_CMD_DO_MOUNT_CONTROL, pitch_deg, 0, 0, 0, 0, 0, M.MAV_MOUNT_MODE_MAVLINK_TARGETING,
                  wait=False)

    def heartbeat(self):
        with self.lock:
            self.m.mav.heartbeat_send(M.MAV_TYPE_ONBOARD_CONTROLLER, M.MAV_AUTOPILOT_INVALID, 0, 0, 0)

    def statustext(self, text, severity=M.MAV_SEVERITY_INFO):
        with self.lock:
            self.m.mav.statustext_send(severity, text[:50].encode())
