"""Frame-time pose interpolation of the flight-controller telemetry (no MAVLink connection needed)."""
import pytest

from brain.mav import FlightController


def fc_with_history():
    fc = FlightController("tcp:127.0.0.1:1")
    fc.t.update(lat=33.70, lon=73.0, rel_alt=80.0, roll=0.0, pitch=0.0, yaw=0.0)
    fc.hist.append((100.0, 33.7000, 73.0000, 80.0, -4.0, 1.0, 350.0))
    fc.hist.append((100.1, 33.7001, 73.0002, 81.0, 4.0, 3.0, 10.0))
    return fc


def test_interpolates_between_samples():
    p = fc_with_history().pose_at(100.05)
    assert p["lat"] == pytest.approx(33.70005)
    assert p["rel_alt"] == pytest.approx(80.5)
    assert p["roll"] == pytest.approx(0.0)


def test_yaw_interpolates_through_north():
    p = fc_with_history().pose_at(100.05)
    assert p["yaw"] == pytest.approx(0.0, abs=1e-6) or p["yaw"] == pytest.approx(360.0, abs=1e-6)


def test_falls_back_to_latest_without_a_timestamp():
    fc = fc_with_history()
    assert fc.pose_at(None)["lat"] == fc.t["lat"]
