"""Rothermel spread model against the published Anderson (1982) fuel-model table
(8 % dead fuel moisture, 100 % live, 5 mi/h midflame wind, flat ground)."""
import pytest

from world.rothermel import fuel_behaviour, length_to_breadth

CH_H = 20.1168 / 3600.0      # chains per hour -> m/s
ANDERSON_TABLE = {           # model: (rate of spread ch/h, flame length ft)
    1: (78, 4.0), 2: (35, 6.0), 3: (104, 12.0), 8: (1.6, 1.0), 9: (7.5, 2.6), 10: (7.9, 4.8),
}


def predict(model):
    fb = fuel_behaviour(model, 0.08, m_herb=1.0, m_woody=1.0)
    ros = fb.r0_m_s * (1 + float(fb.phi_w(5 * 0.44704)))
    intensity = fb.ir_kw_m2 * ros * fb.tau_s                  # Byram, kW/m
    flame_ft = 0.0775 * intensity ** 0.46 / 0.3048
    return ros, flame_ft


@pytest.mark.parametrize("model", sorted(ANDERSON_TABLE))
def test_rate_of_spread_matches_anderson(model):
    ros, _ = predict(model)
    ref = ANDERSON_TABLE[model][0] * CH_H
    assert ros == pytest.approx(ref, rel=0.10)


@pytest.mark.parametrize("model", sorted(ANDERSON_TABLE))
def test_flame_length_matches_anderson(model):
    _, fl = predict(model)
    assert fl == pytest.approx(ANDERSON_TABLE[model][1], rel=0.10)


def test_brush_model_within_25_percent():
    ros, _ = predict(5)
    assert ros == pytest.approx(18 * CH_H, rel=0.25)


def test_wetter_fuel_spreads_slower_and_extinguishes():
    dry = fuel_behaviour(1, 0.04).r0_m_s
    wet = fuel_behaviour(1, 0.10).r0_m_s
    assert dry > wet > 0
    assert fuel_behaviour(1, 0.13).r0_m_s == 0.0       # above FM1 moisture of extinction (12 %)


def test_slope_and_wind_increase_spread():
    fb = fuel_behaviour(2, 0.06)
    assert float(fb.phi_s(0.3)) > float(fb.phi_s(0.1)) > 0
    assert float(fb.phi_w(4.0)) > float(fb.phi_w(1.0)) > 0


def test_ellipse_gets_longer_with_wind():
    assert float(length_to_breadth(0.0)) == pytest.approx(1.0, abs=0.01)
    assert float(length_to_breadth(5.0)) > float(length_to_breadth(2.0)) > 1.0
