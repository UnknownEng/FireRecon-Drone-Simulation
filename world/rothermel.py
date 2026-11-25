"""Rothermel (1972) surface fire spread with the Albini (1976) / BEHAVE formulation.

Standard Anderson (1982) fuel models, wind + slope combined as vectors (Rothermel / FARSITE),
effective wind speed and the Anderson (1983) length-to-breadth ratio of the fire ellipse.
Units inside are the original imperial ones (lb, ft, Btu, min); public results are SI.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TONS_AC_TO_LB_FT2 = 0.0459137
FT = 0.3048

# Anderson (1982) 13 fuel models: loads (t/ac) 1h, 10h, 100h, live herb, live woody; SAV 1h, live (1/ft);
# depth (ft); dead moisture of extinction (fraction). 10h SAV = 109, 100h SAV = 30.
ANDERSON = {
    1:  dict(name="short grass",                 w=(0.74, 0.0, 0.0, 0.0, 0.0), sav=(3500, 1500), depth=1.0, mx=0.12),
    2:  dict(name="timber grass and understory", w=(2.0, 1.0, 0.5, 0.5, 0.0),  sav=(3000, 1500), depth=1.0, mx=0.15),
    3:  dict(name="tall grass",                  w=(3.01, 0.0, 0.0, 0.0, 0.0), sav=(1500, 1500), depth=2.5, mx=0.25),
    5:  dict(name="brush",                       w=(1.0, 0.5, 0.0, 0.0, 2.0),  sav=(2000, 1500), depth=2.0, mx=0.20),
    8:  dict(name="closed timber litter",        w=(1.5, 1.0, 2.5, 0.0, 0.0),  sav=(2000, 1500), depth=0.2, mx=0.30),
    9:  dict(name="hardwood / long-needle pine litter", w=(2.92, 0.41, 0.15, 0.0, 0.0), sav=(2500, 1500), depth=0.2, mx=0.25),
    10: dict(name="timber litter and understory", w=(3.01, 2.0, 5.01, 0.0, 2.0), sav=(2000, 1500), depth=1.0, mx=0.25),
}

RHO_P = 32.0       # particle density lb/ft3
HEAT = 8000.0      # low heat content Btu/lb
S_T, S_E = 0.0555, 0.010


@dataclass
class FuelBehaviour:
    """Wind/slope independent part of Rothermel for one fuel model + moisture scenario."""
    model: int
    r0_m_s: float          # no-wind, no-slope rate of spread
    ir_kw_m2: float        # reaction intensity
    tau_s: float           # flame residence time (Anderson 1969: 384/sigma min)
    beta_ratio: float
    sigma: float
    C: float
    B: float
    E: float
    beta: float
    heavy_load_kg_m2: float   # 10h + 100h + live woody (smoulders after the flame front)
    load_kg_m2: float

    def phi_w(self, midflame_ms):
        u = np.asarray(midflame_ms, float) / FT * 60.0  # ft/min
        # Rothermel wind limit: U <= 0.9 * I_R (Btu/ft2/min)
        u = np.minimum(u, 0.9 * self.ir_kw_m2 / 0.1891)
        return self.C * u ** self.B * self.beta_ratio ** (-self.E)

    def phi_s(self, tan_slope):
        return 5.275 * self.beta ** (-0.3) * np.asarray(tan_slope, float) ** 2

    def effective_wind_ms(self, phi_e):
        """Wind speed that alone would give phi_e (used for the ellipse shape)."""
        u = (np.maximum(phi_e, 0) * self.beta_ratio ** self.E / self.C) ** (1 / self.B)  # ft/min
        return u * FT / 60.0


def fuel_behaviour(model: int, m1h=0.08, m10h=None, m100h=None, m_herb=1.2, m_woody=1.0) -> FuelBehaviour:
    fm = ANDERSON[model]
    m10h = m1h + 0.01 if m10h is None else m10h
    m100h = m1h + 0.02 if m100h is None else m100h
    w = np.array(fm["w"]) * TONS_AC_TO_LB_FT2
    sav = np.array([fm["sav"][0], 109.0, 30.0, fm["sav"][1], fm["sav"][1]])
    moist = np.array([m1h, m10h, m100h, m_herb, m_woody])
    live = np.array([False, False, False, True, True])
    present = w > 0
    depth, mx_dead = fm["depth"], fm["mx"]

    a = np.where(present, sav * w / RHO_P, 0.0)
    a_dead, a_live = a[~live].sum(), a[live].sum()
    a_tot = a_dead + a_live
    f = np.where(live, a / max(a_live, 1e-12), a / max(a_dead, 1e-12))
    f_dead, f_live = a_dead / a_tot, a_live / a_tot

    sig_dead = np.sum((f * sav)[~live])
    sig_live = np.sum((f * sav)[live]) if a_live > 0 else 0.0
    sigma = f_dead * sig_dead + f_live * sig_live

    beta = w.sum() / (RHO_P * depth)
    beta_op = 3.348 * sigma ** -0.8189
    ratio = beta / beta_op
    gmax = sigma ** 1.5 / (495 + 0.0594 * sigma ** 1.5)
    A = 133 * sigma ** -0.7913
    gamma = gmax * ratio ** A * np.exp(A * (1 - ratio))

    def damp(mf, mx):
        rm = min(mf / mx, 1.0) if mx > 0 else 1.0
        if rm >= 1.0:
            return 0.0          # at / above the moisture of extinction the fuel doesn't carry fire
        return max(0.0, 1 - 2.59 * rm + 5.11 * rm ** 2 - 3.52 * rm ** 3)

    eta_s = min(1.0, 0.174 * S_E ** -0.19)
    wn = w * (1 - S_T)
    wn_dead = np.sum((f * wn)[~live])
    wn_live = np.sum((f * wn)[live])
    mf_dead = np.sum((f * moist)[~live])
    mf_live = np.sum((f * moist)[live]) if a_live > 0 else 0.0
    eta_dead = damp(mf_dead, mx_dead)
    eta_live = 0.0
    if a_live > 0:
        num = np.sum(np.where(~live & present, w * np.exp(-138.0 / sav), 0.0))
        den = np.sum(np.where(live & present, w * np.exp(-500.0 / sav), 0.0))
        wprime = num / max(den, 1e-12)
        mx_live = max(mx_dead, 2.9 * wprime * (1 - mf_dead / mx_dead) - 0.226)
        eta_live = damp(mf_live, mx_live)
    ir = gamma * HEAT * eta_s * (wn_dead * eta_dead + wn_live * eta_live)  # Btu/ft2/min

    xi = np.exp((0.792 + 0.681 * sigma ** 0.5) * (beta + 0.1)) / (192 + 0.2595 * sigma)
    rho_b = w.sum() / depth
    eps = np.where(present, np.exp(-138.0 / sav), 0.0)
    qig = 250 + 1116 * moist
    sink = rho_b * (f_dead * np.sum((f * eps * qig)[~live]) + f_live * np.sum((f * eps * qig)[live]))
    r0 = ir * xi / sink if sink > 0 else 0.0  # ft/min

    C = 7.47 * np.exp(-0.133 * sigma ** 0.55)
    B = 0.02526 * sigma ** 0.54
    E = 0.715 * np.exp(-3.59e-4 * sigma)
    tau = 384.0 / sigma * 60.0
    heavy = (fm["w"][1] + fm["w"][2] + fm["w"][4]) * 0.2242   # t/ac -> kg/m2
    return FuelBehaviour(model, r0 * FT / 60.0, ir * 0.1891, tau, ratio, sigma, C, B, E, beta,
                         heavy, sum(fm["w"]) * 0.2242)


def length_to_breadth(eff_wind_ms):
    """Anderson (1983) fire ellipse length/breadth from (effective) midflame wind."""
    u = np.asarray(eff_wind_ms, float) * 2.23694  # mph
    return np.clip(0.936 * np.exp(0.2566 * u) + 0.461 * np.exp(-0.1548 * u) - 0.397, 1.0, 8.0)


def ellipse_ros(head_ros, ecc, cos_angle):
    """ROS in a direction at angle theta from the head direction (Richards elliptical model)."""
    return head_ros * (1 - ecc) / (1 - ecc * cos_angle)
