"""Ray / terrain intersection, including shallow rays (a fire first seen far away near the horizon)."""
import math

import numpy as np
import pytest

from common.geo import LocalFrame
from common.terrain import TerrainGrid


@pytest.fixture(scope="module")
def slope():
    frame = LocalFrame(33.7, 73.0, 500.0)
    # ground rising 0.1 m per metre towards the north, 500 m AMSL at the origin
    def elevation(lat, lon):
        e, n = frame.to_enu(lat, lon)
        return 500.0 + 0.1 * np.asarray(n)
    return TerrainGrid(frame, (0.0, 0.0), 3000.0, 10.0, elevation)


def ray(depression_deg, bearing_deg=0.0):
    d, b = math.radians(depression_deg), math.radians(bearing_deg)
    return np.array([[math.cos(d) * math.sin(b), math.cos(d) * math.cos(b), -math.sin(d)]])


@pytest.mark.parametrize("dep", [3.0, 6.0, 20.0, 60.0])
def test_march_hits_sloped_ground_exactly(slope, dep):
    cam = (0.0, 0.0, 80.0)
    e, n, u, valid, t = slope.march(cam, ray(dep), 3000.0)
    # analytic: 80 - n tan(dep) = 0.1 n  ->  n = 80 / (tan(dep) + 0.1)
    n_true = 80.0 / (math.tan(math.radians(dep)) + 0.1)
    assert valid[0]
    assert n[0] == pytest.approx(n_true, abs=1.0)


def test_march_reports_miss_above_horizon(slope):
    _, _, _, valid, _ = slope.march((0.0, 0.0, 80.0), ray(-10.0), 1500.0)   # climbs faster than the 5.7 deg slope
    assert not valid[0]
