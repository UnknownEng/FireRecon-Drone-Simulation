"""Head-fire direction and rate of spread from a per-bearing spread-rate profile (shared by the brain and the
simulator truth so both use the same definition)."""
from __future__ import annotations

import numpy as np


def head_of(profile, smooth_deg=10):
    """profile: {bearing_deg: ROS}. Head = max of the +-smooth_deg smoothed profile; back = opposite side.
    Returns (head_bearing, head_ros, back_ros) or (None, None, None)."""
    if not profile:
        return None, None, None
    bs = np.array(sorted(profile), float)
    vs = np.array([profile[b] for b in sorted(profile)], float)
    sm = np.array([np.mean(vs[np.abs((bs - b + 180) % 360 - 180) <= smooth_deg]) for b in bs])
    i = int(np.argmax(sm))
    head_b, head = float(bs[i]), float(sm[i])
    back = (head_b + 180) % 360
    near = np.abs((bs - back + 180) % 360 - 180) <= 20
    return head_b, head, (float(np.mean(vs[near])) if near.any() else None)


def theil_sen(ts, vs, min_dt=10.0):
    """Median of pairwise slopes (robust to jumps / outliers)."""
    ts, vs = np.asarray(ts, float), np.asarray(vs, float)
    if len(ts) < 6 or np.ptp(ts) < 45:
        return None
    i, j = np.triu_indices(len(ts), 1)
    dt = ts[j] - ts[i]
    ok = dt > min_dt
    if ok.sum() < 5:
        return None
    return float(np.median((vs[j] - vs[i])[ok] / dt[ok]))
