"""Camera drivers. Sim drivers fetch from the world simulator; real drivers run on the Pi 5."""
from __future__ import annotations

import time
import urllib.request

import cv2
import numpy as np


class SimThermal:
    """Radiometric frames rendered by the world sim from the drone's true pose."""

    def __init__(self, base_url):
        self.base = base_url.rstrip("/")
        self.last_time = None     # capture time of the last frame (for pose interpolation)

    def read(self, gimbal_pitch):
        with urllib.request.urlopen(f"{self.base}/sim/thermal?gimbal={gimbal_pitch:.1f}", timeout=3) as r:
            h, w = map(int, r.headers["X-Shape"].split(","))
            self.last_time = float(r.headers.get("X-Time", time.time()))
            return np.frombuffer(r.read(), np.float16).reshape(h, w).astype(np.float32)


class SimRGB:
    """Pi-camera frames, rendered by the photoreal 3D view (browser) from the drone pose."""

    def __init__(self, base_url):
        self.base = base_url.rstrip("/")
        self.last = None

    def read(self):
        try:
            with urllib.request.urlopen(f"{self.base}/sim/rgb", timeout=2) as r:
                if r.status == 200:
                    img = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        self.last = img
        except Exception:
            pass
        return self.last


# ------------------------------------------------------------------ real hardware (Pi 5)
class UVCThermal:
    """InfiRay P2 Pro / Topdon TC001 over USB-UVC. The lower half of the 256x384 YUYV frame
    carries 16-bit raw radiometric data: T(C) = raw / 64 - 273.15."""

    def __init__(self, dev=0):
        self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        self.last_time = None

    def read(self, gimbal_pitch=None):
        ok, frame = self.cap.read()
        self.last_time = time.time() - 0.03        # ~ sensor readout + USB transfer latency
        if not ok:
            return None
        raw = frame.reshape(384, 256, 2)[192:, :, :]
        val = raw[..., 0].astype(np.uint16) | (raw[..., 1].astype(np.uint16) << 8)
        return val.astype(np.float32) / 64.0 - 273.15


class MLX90640Thermal:
    """32x24 Melexis MLX90640 on I2C (cheap option)."""

    def __init__(self):
        import adafruit_mlx90640  # noqa
        import board  # noqa
        import busio  # noqa
        i2c = busio.I2C(board.SCL, board.SDA, frequency=800000)
        self.mlx = adafruit_mlx90640.MLX90640(i2c)
        self.mlx.refresh_rate = adafruit_mlx90640.RefreshRate.REFRESH_8_HZ
        self.buf = [0.0] * 768

    def read(self, gimbal_pitch=None):
        self.mlx.getFrame(self.buf)
        return np.array(self.buf, np.float32).reshape(24, 32)


class PiCamera:
    """Raspberry Pi Camera Module 3 via picamera2."""

    def __init__(self, w=640, h=480):
        from picamera2 import Picamera2  # noqa
        self.cam = Picamera2()
        self.cam.configure(self.cam.create_video_configuration(main={"size": (w, h), "format": "RGB888"}))
        self.cam.start()
        time.sleep(0.5)

    def read(self):
        return self.cam.capture_array()


def fire_colour_mask(bgr):
    """RGB fire cue: bright, saturated red/orange/yellow pixels (used as a 2nd sensor confirmation)."""
    if bgr is None:
        return None, 0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 90, 190), (35, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m, int(cv2.countNonZero(m))
