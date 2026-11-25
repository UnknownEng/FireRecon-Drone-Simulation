# Brain accuracy evaluation

`tools/evaluate.py` flies the brain's survey orbit over 10 different fires (real land cover and terrain around
the test area, different ignition points, winds, gusts and fuel dryness) with every error source on:

* thermal camera: tilt-servo lag, mounting / boresight error, unstabilised roll, vibration, radiometric gain /
  offset error, drift, vignetting, shutter (FFC) freezes, smoke attenuation and emission, NETD noise, 600 C saturation
* navigation: GNSS/EKF position random walk (0.7 m), baro drift (0.8 m), compass yaw bias (1.2 deg) and smooth yaw
  noise, 60 ms telemetry latency, bank angle in turns
* a 30 m (SRTM-class) DEM on the Pi while the world uses a 4 m one

At the end of the survey (3 laps) the brain's numbers are compared with the simulator truth. The rate of spread
truth is measured the same way as the brain (growth of the true burned area's extent per direction, from the
brain's own reference point, over the same window).

| Scenario | True area (m2) | Area error | IoU | Centroid error (m) | True ROS (m/min) | Brain ROS | ROS error | Direction error |
|---|---|---|---|---|---|---|---|---|
| base | 12105 | +0.7 % | 0.68 | 10.0 | 4.46 | 5.88 | +32 % | 40 deg |
| calm | 1485 | +4.6 % | 0.85 | 0.9 | 1.32 | 1.79 | +36 % | 20 deg |
| strong-wind | 12978 | +33.2 % | 0.67 | 17.6 | 8.98 | 9.74 | +8 % | 40 deg |
| north-wind | 5058 | +3.7 % | 0.69 | 7.1 | 4.83 | 4.87 | +1 % | 0 deg |
| east-wind | 7785 | -0.5 % | 0.83 | 3.6 | 3.64 | 2.60 | -29 % | 0 deg |
| damp | 9441 | +1.7 % | 0.81 | 3.9 | 2.73 | 2.10 | -23 % | 20 deg |
| very-dry | 7542 | -0.6 % | 0.92 | 2.1 | 2.09 | 2.83 | +35 % | 40 deg |
| south-gusty | 8820 | -1.4 % | 0.88 | 2.7 | 1.55 | 1.99 | +28 % | 70 deg |
| west-wind | 1350 | +21.1 % | 0.56 | 5.0 | 1.01 | 1.16 | +15 % | 100 deg |
| nw-moderate | 11259 | -3.4 % | 0.89 | 4.0 | 3.44 | 2.21 | -36 % | 20 deg |

| Summary | |
|---|---|
| Area, mean absolute error | 7.1 % (bias +5.9 %) |
| Perimeter overlap (IoU), mean / worst | 0.78 / 0.56 |
| Fire centroid error, mean | 5.7 m |
| Head rate of spread, mean / median absolute error | 24 % / 28 % (bias +7 %) |
| Head direction error, median / max | 30 deg / 100 deg |

For comparison, the first version of the brain (fused max temperature, no registration) under the same errors on
the `base` fire: area +182 %, IoU 0.35, ROS -94 %, direction 120 deg off.

## Where the remaining error comes from

* **Small fires** (`calm`, `west-wind`, ~0.14 ha): a 1-2 m edge error is a large fraction of the area.
* **Camera tilt error** (`strong-wind`, 1.3 deg servo trim error): a tilt error stretches the fire towards / away
  from the drone. The brain learns part of it in flight (boresight calibration from the orbit) but not all; a
  pre-flight boresight calibration fixes it on the real drone.
* **Rate of spread** is measured over the 2-4 minutes after lap 1; a slow fire moves only 5-15 m in that time, so
  1-2 m of residual mapping error is 10-30 % of it. Longer surveys measure it better.

## Overlays

Grey = true burned area, red = true flames, cyan = brain perimeter, yellow = brain says burned but truth doesn't.

<img src="images/base.png" width="32%" alt="base">
<img src="images/strong-wind.png" width="32%" alt="strong-wind">
<img src="images/nw-moderate.png" width="32%" alt="nw-moderate">
<img src="images/very-dry.png" width="32%" alt="very-dry">
<img src="images/east-wind.png" width="32%" alt="east-wind">
<img src="images/damp.png" width="32%" alt="damp">

Reproduce: `python tools/evaluate.py` (about 10 min per scenario at 8 fps; `--fps 4` is faster).
