"""Behaviour of the cellular fire-spread model on synthetic (flat / sloped) ground, no map data needed."""
import math

import numpy as np
import pytest

from common.geo import LocalFrame
from world.fire_model import BURNED, BURNING, FireModel


def cfg(wind=4.0, wfrom=270.0, moist=0.05, size=240, preburn=0.0):
    return {"fire": {"cell_m": 3.0, "grid_size_m": size, "seed": 1, "ignition": {"lat": 33.7, "lon": 73.0},
                     "wind_speed_ms": wind, "wind_from_deg": wfrom, "fuel_moisture": moist, "time_scale": 1.0,
                     "wind_variability": 0.0, "preburn_minutes": preburn}}


class Plane:
    """Terrain stub: a plane rising towards `up_bearing` with the given slope (rise/run)."""

    def __init__(self, slope, up_bearing):
        self.s, self.b = slope, math.radians(up_bearing)

    def height(self, e, n):
        return self.s * (np.asarray(e) * math.sin(self.b) + np.asarray(n) * math.cos(self.b))


class FlatScene:
    def __init__(self, terrain=None, road=False):
        self.terrain = terrain or Plane(0.0, 0.0)
        self.road = road

    def fuel_and_cover(self, ee, nn):
        n = ee.shape
        cov = {"canopy": np.zeros(n), "grass": np.ones(n), "dry": np.zeros(n), "paved": np.zeros(n)}
        fuel = np.ones(n, np.float32)
        if self.road:   # a 9 m wide road 30 m east of the ignition, running north-south
            fe = ee - ee.mean()
            fuel[(fe > 30) & (fe < 39)] = 0.0
        return fuel, cov


def run(model, minutes):
    for k in range(int(minutes * 6)):
        model.advance(10.0, now=10.0 * (k + 1))
    return model


def extent(model, bearing):
    rows, cols = np.nonzero(model.state > 0)
    e, n = model.grid_to_enu(rows, cols)
    de, dn = e - model.ign_e, n - model.ign_n
    b = math.radians(bearing)
    return float(np.max(de * math.sin(b) + dn * math.cos(b)))


def test_head_fire_runs_downwind():
    m = run(FireModel(cfg(wind=4.0, wfrom=270.0), LocalFrame(33.7, 73.0), FlatScene()), 6)
    down, up = extent(m, 90.0), extent(m, 270.0)
    assert down > 3 * up                      # wind from the west: the head runs east
    tr = m.truth()
    assert abs((tr["spread_direction_deg"] - 90 + 180) % 360 - 180) <= 30


def test_fire_runs_faster_upslope():
    m = run(FireModel(cfg(wind=0.0), LocalFrame(33.7, 73.0), FlatScene(Plane(0.4, 0.0))), 6)
    assert extent(m, 0.0) > 1.5 * extent(m, 180.0)    # 40 % slope rising to the north


def test_road_stops_the_fire():
    m = run(FireModel(cfg(wind=5.0, wfrom=270.0), LocalFrame(33.7, 73.0), FlatScene(road=True)), 8)
    assert extent(m, 90.0) < 33                       # never crosses the 9 m road at 30 m east


def test_lifecycle_and_temperatures():
    m = run(FireModel(cfg(), LocalFrame(33.7, 73.0), FlatScene()), 5)
    assert (m.state == BURNING).any() and (m.state == BURNED).any()
    assert m.temp[m.state == BURNING].max() > 400      # flames
    burned = m.temp[m.state == BURNED]
    assert burned.min() > 5                           # black ash stays warmer than the surroundings
    assert m.truth()["head_ros_m_per_min"] > 0


def test_moisture_slows_the_fire():
    dry = run(FireModel(cfg(moist=0.04), LocalFrame(33.7, 73.0), FlatScene()), 4).burned_area_m2()
    wet = run(FireModel(cfg(moist=0.09), LocalFrame(33.7, 73.0), FlatScene()), 4).burned_area_m2()
    assert dry > 1.5 * wet
