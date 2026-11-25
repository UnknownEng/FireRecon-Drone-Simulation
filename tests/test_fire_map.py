"""The brain's fire mapper on a synthetic fire seen from a survey orbit (flat ground, simulated thermal camera
with its gimbal / sensor errors and a compass yaw bias the mapper has to calibrate out)."""
import math

import numpy as np
import pytest

from brain.fire_map import FireMapper
from common.geo import LocalFrame
from world.fire_model import FireModel
from world.thermal_render import ThermalCamera
from tests.test_fire_model import FlatScene, cfg

CAM = {"width": 256, "height": 192, "hfov_deg": 56.0, "fps": 8, "max_temp_c": 600}


def survey(yaw_bias=0.0, seconds=150, fps=4.0):
    frame = LocalFrame(33.7, 73.0)
    fire = FireModel(cfg(wind=2.0, wfrom=225.0, size=300, preburn=5.0), frame, FlatScene())
    cam = ThermalCamera(CAM, fire, (0.0, 0.0), seed=4)
    mapper = FireMapper(frame, (33.7, 73.0), CAM, 150.0, terrain=None, size_m=400.0)
    R, alt, speed = 110.0, 80.0, 7.0
    t, dt = 0.0, 1.0 / fps
    res = None
    while t < seconds:
        ph = speed * t / R
        pe, pn = fire.ign_e + R * math.cos(ph), fire.ign_n + R * math.sin(ph)
        yaw = math.degrees(math.atan2(fire.ign_e - pe, fire.ign_n - pn)) % 360
        g = -math.degrees(math.atan2(alt, R))
        if int(t * fps) % int(fps) == 0:
            fire.advance(1.0, now=t)
        temp = cam.render((pe, pn, alt), yaw, g, roll=0.0, pitch=0.0, t=t)
        lat, lon = frame.to_ll(pe, pn)
        mapper.ingest(temp, {"lat": float(lat), "lon": float(lon), "rel_alt": alt, "yaw": (yaw + yaw_bias) % 360,
                             "roll": 0.0}, g, t=t)
        if int(t * fps) % int(3 * fps) == 0:
            res = mapper.analyse(t=t) or res
        t += dt
    return fire, mapper, mapper.analyse(t=t) or res, cam


@pytest.fixture(scope="module")
def biased():
    return survey(yaw_bias=1.5)


def test_area_close_to_truth(biased):
    fire, _, res, _ = biased
    assert res is not None
    assert res["stats"]["area_m2"] == pytest.approx(fire.burned_area_m2(), rel=0.20)


def test_centroid_close_to_truth(biased):
    fire, _, res, _ = biased
    from common.geo import haversine_m
    c = res["stats"]["centroid"]
    assert haversine_m(c[0], c[1], *fire.truth()["centroid"]) < 8.0


def test_registration_learns_the_camera_tilt_error(biased):
    _, mapper, _, cam = biased
    # the simulated servo gimbal has a mounting / trim error; the brain learns (part of) it from the orbit:
    # same sign, at least 15 % of it, never overshooting
    b = cam.gimbal.bias_pitch
    assert np.sign(mapper.c_pitch) == np.sign(b)
    assert 0.15 * abs(b) <= abs(mapper.c_pitch) <= 1.3 * abs(b) + 0.2


def test_shutter_freeze_frames_are_skipped():
    frame = LocalFrame(33.7, 73.0)
    m = FireMapper(frame, (33.7, 73.0), CAM, 150.0)
    img = np.full((192, 256), 30.0, np.float32)
    pose = {"lat": 33.7, "lon": 73.0, "rel_alt": 80.0, "yaw": 0.0}
    m.ingest(img, pose, -45.0, t=1.0)
    m.ingest(img.copy(), pose, -45.0, t=1.1)
    assert m.frames == 1 and m.skipped == 1
