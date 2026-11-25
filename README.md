# FireRecon: Autonomous Wildfire Reconnaissance Drone (Simulation)

Software-in-the-loop simulation of an autonomous fire-recon quadcopter: an **ArduPilot H743** flight controller
(real ArduCopter firmware running as SITL) plus a **Raspberry Pi 5** companion "brain" that finds a reported
fire with a thermal camera, maps its edge in GPS, measures how fast it spreads, streams an OSD video over an
analog VTX to a phone, and flies home on its own. The brain code is the same Python that runs on the Pi.

The recorded mission is turned into a video twice: once with the live CesiumJS 3D view, and once as an
offline **Unreal Engine 5** render built entirely from free map data.

<p align="center">
  <img src="media/images/demo.gif" width="720" alt="Thermal survey orbit around the fire (Unreal Engine render)">
</p>

| Video | Length | |
|---|---|---|
| [Full mission: Unreal Engine 5 render](media/videos/fire_recon_mission_unreal_engine.mp4) | 2:29 | 3,673 rendered frames, Lumen lighting, flame cards + NiagaraFluids smoke, real terrain, imagery, buildings, trees |
| [Same mission: live CesiumJS view](media/videos/fire_recon_mission_cesium_browser.mp4) | 2:28 | Real-time renderer used while the simulation runs |

Both videos show the telemetry, the Pi's live fire analysis next to the simulator's ground truth, the VTX
picture-in-picture (OSD + thermal), the final report and the phone screens.

---

## What it does

1. **Pre-flight**: waits for GPS lock and EKF alignment, sets mission parameters.
2. **Take-off and transit**: GUIDED mode, climbs, flies to the *reported* fire location (deliberately ~40 m off)
   with the gimbal tilted forward and the thermal camera scanning.
3. **Fire detection**: the hot blob is ray-cast to the ground and the drone re-targets onto the real fire.
4. **Thermal survey**: three orbits at 80 m with the camera on the fire centre. Lap 1 maps the whole fire,
   laps 2 and 3 measure its rate of spread.
5. **Return to launch**: ArduPilot RTL brings it home and lands.
6. **Report**: JSON, KML (Google Earth), GeoJSON (QGIS), CSV and images are written to the Pi's SD card and
   shown on the phone.

<p align="center">
  <img src="media/images/fire_detected.jpg" width="49%" alt="Fire detected">
  <img src="media/images/thermal_survey.jpg" width="49%" alt="Thermal survey orbit">
</p>

## Architecture

```
 ┌────────────────────────────┐  MAVLink tcp:5760  ┌────────────────────────────────────┐
 │ ArduPilot SITL (ArduCopter)│◄──────────────────►│ brain/  (runs on the Raspberry Pi 5)│
 │  = the H743 flight control │                    │  mission state machine              │
 └─────────────┬──────────────┘                    │  thermal fire detection + mapping   │
               │ MAVLink tcp:5762 (true state)     │  GPS perimeter, rate of spread      │
 ┌─────────────▼──────────────────────────────┐    │  OSD compositor -> analog VTX       │
 │ world/  (simulated physical world)         │◄───┤  report writer (SD card)            │
 │  wildfire spread (wind / fuel / moisture)  │    └────────────────────────────────────┘
 │  radiometric thermal camera (InfiRay P2 Pro)│  thermal frames / Pi-cam frames / VTX video
 │  3D world        http://localhost:8080      │
 │  phone receiver  http://<PC-IP>:8080/mobile │
 └─────────────────────────────────────────────┘
```

## What the brain measures

| Output | Method |
|---|---|
| Georeferencing | Each thermal pixel is ray-cast onto a 30 m DEM (SRTM-class, pre-loaded on the Pi) from the EKF position, yaw, roll and gimbal tilt |
| Online calibration | Every frame's hot pixels are registered to the recently observed flame front: a camera tilt (boresight) correction and a world-frame offset (GNSS drift) are learnt in flight |
| Fire perimeter (GPS polygon) | Cells seen hot in several frames; edge at half maximum between background and the local flame temperature (no mixed-pixel halo, saturation-aware); the cooled interior enclosed by the flame ring, plus the warm burn scar where the ring is open |
| Active flame front, hotspots | Cells above 150 °C in the last seconds; local maxima |
| Area, perimeter length, centroid | Polygon geometry (area-weighted centroid) in a local ENU frame |
| Rate of spread (head and backing) and direction | Extent of the burned area per 10° direction tracked over time (robust Theil–Sen slope), from the end of lap 1; head = fastest direction |
| Growth rate, fire radiative power | Area slope; Stefan–Boltzmann on the hot pixels |
| Fireline intensity, flame length, suppression guidance | Byram: I = HPA·R, L = 0.0775·I^0.46 |
| Projected perimeter +30 / +60 min | Each vertex advanced by the rate of spread for its bearing |
| Threat to home | Distance, bearing and ETA of the head fire |

Shutter (FFC) freezes of the camera are detected and skipped.

### How accurate is it?

[`tools/evaluate.py`](tools/evaluate.py) flies the survey over **10 different fires** (ignition points, winds, gusts,
dryness) with every camera and navigation error switched on and compares the brain with the simulator truth.
Full table and overlays: [`docs/evaluation`](docs/evaluation/README.md).

| | Brain v1 (same errors) | Now (10 fires) |
|---|---|---|
| Burned area, mean error | +182 % | **7 %** |
| Perimeter overlap (IoU) | 0.35 | **0.78** |
| Fire centroid | 111 m off | **5.7 m** |
| Head rate of spread, mean error | -94 % | **24 %** |
| Head direction, median error | 120° | **30°** |

Sample output from the recorded SITL mission (ArduPilot flight in gusty 4.5 m/s wind) is in
[`examples/sample_mission`](examples/sample_mission). Truth is taken at the end of the survey:

| | Measured by the drone | Simulator truth |
|---|---|---|
| Burned area | 15,172 m² (1.52 ha) | 12,366 m² |
| Perimeter | 824 m | 682 m |
| Head rate of spread | 7.8 m/min | 8.9 m/min |
| Spread direction | 60° ENE | 70° |
| Fire centroid | 33.70152 N, 73.02503 E | 2 m away |
| Fireline intensity / flame length | 454 kW/m / 1.3 m | 306 kW/m (model) |

In the full ArduPilot flight the area comes out ~20 % high (the gusty attitude adds a little edge blur that the
fast evaluation doesn't have); rate of spread, direction and position are close.

<p align="center">
  <img src="media/images/mission_report.jpg" width="49%" alt="Mission report">
  <img src="media/images/phone_screens.jpg" width="49%" alt="Phone screens">
</p>

## How realistic is the simulation?

| Part | Model |
|---|---|
| Flight | Real ArduCopter firmware (SITL) with wind and turbulence. The world serves the DEM to ArduPilot over MAVLink (`TERRAIN_REQUEST` / `TERRAIN_DATA`, like a ground station), so the simulated ground follows the real hills (`SIM_TERRAIN`) |
| Fire spread | Rothermel (1972) surface spread with standard Anderson fuel models picked from the real land cover (open pine with grass understory, pine litter, grass, dry grass; roads and buildings don't burn), fuel moisture, wind adjustment factors, terrain slope from the DEM, wind and slope combined as vectors, Anderson (1983) fire ellipse, gusty wind, minimum-travel-time spread on a 16-neighbour grid. Checked against the published Anderson fuel-model table (within 4 % for six models) |
| Fire heat | Flaming temperature from Byram intensity, flame residence + front crossing time, smouldering of heavy fuel, cooling ash that stays warmer than the ground in the sun; a smoke plume carried downwind |
| Thermal camera | InfiRay P2 Pro geometry and 600 °C saturation; tilt-servo lag and rate limit, mounting / boresight error, unstabilised roll, vibration, radiometric gain / offset error and drift, vignetting, fixed-pattern + temporal noise, shutter (FFC) freezes, smoke extinction and emission, atmosphere |
| Navigation seen by the brain | ArduPilot's own EKF estimate (not the truth); the Pi has only a 30 m DEM while the world uses 4 m |

`tools/fire_check.py` runs the fire model alone; `python -m pytest` runs the tests (Rothermel against the
Anderson table, fire behaviour with wind / slope / firebreaks, terrain ray casting, the brain's mapping and
calibration on a simulated survey, pose interpolation).

## Quick start (Windows)

Requirements: Python 3.11+ (tested on 3.12), Chrome or Edge, about 200 MB of disk for cached map data.

```powershell
git clone https://github.com/UnknownEng/FireRecon-Drone-Simulation.git
cd FireRecon-Drone-Simulation
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe tools\get_sitl.py      # ArduCopter SITL (~18 MB) from firmware.ardupilot.org
.venv\Scripts\python.exe run_sim.py
```

Tests: `.venv\Scripts\python.exe -m pip install -r requirements-dev.txt` then `.venv\Scripts\python.exe -m pytest`.

Two browser tabs open: the 3D world and the phone (VTX) view. About 20 s later the brain starts the mission.
Map data (terrain, imagery, buildings) is downloaded on the first run and cached in `data/`. No API keys are needed.

* **Fly by hand:** `run_sim.py --no-brain`, then connect Mission Planner or QGroundControl to `tcp:127.0.0.1:5760`.
* **Phone view on a real phone:** same Wi-Fi, open `http://<your-PC-IP>:8080/mobile`. It emulates an analog
  5.8 GHz receiver (snow increases with distance).
* **Keep the 3D tab visible:** the Pi-camera picture is rendered by that tab. The thermal pipeline works without it.

On Linux/WSL, build SITL from the ArduPilot source (`./waf configure --board sitl && ./waf copter`) and copy
`build/sitl/bin/arducopter` to `sitl/ArduCopter.elf`.

## Recording a mission and making the video

```powershell
.venv\Scripts\python.exe tools\record_mission.py   # flies a full mission headless, records frames + telemetry
.venv\Scripts\python.exe tools\make_video.py       # overlays, analysis cards, report and phone screens -> videos/
```

### Unreal Engine 5 render (optional)

`tools/unreal_render.py` re-renders the recorded mission offline in UE 5 with Movie Render Queue. The world is
built from free data by `tools/export_unreal_world.py` (AWS Terrain Tiles, Esri World Imagery, OpenStreetMap
buildings, ~10,000 trees placed on the imagery's canopy). Flames are glowing, flickering flame cards along the burning
front (sized from the fire model's intensity, lifted into the crowns where trees torch); smoke is NiagaraFluids volumetric sims per 30 m cell. Runs on a laptop
GPU (MX450): about 2 hours for the full mission (~2 s per frame).
Setup and details: [`unreal/README.md`](unreal/README.md).

<p align="center"><img src="media/images/video_overview.jpg" width="90%" alt="Frames from the Unreal Engine render"></p>

## Configuration (`config.json`)

| Section | Settings |
|---|---|
| `home` | Take-off location (anywhere in the world; ground altitude read from the free DEM) |
| `fire` | Ignition point, wind speed/direction, fuel moisture, `time_scale`, `preburn_minutes` |
| `mission` | Reported location, altitudes, orbit radius, laps, speeds, low-battery RTL % |
| `cameras` | Thermal sensor (resolution, FOV, saturation), Pi-cam FOV, fire threshold |
| `google_maps_api_key`, `cesium_ion_token` | Optional, for Google Photorealistic 3D Tiles. Leave empty for the free-data world. Don't commit real keys. |

## Repository layout

| Path | Contents |
|---|---|
| `brain/` | Raspberry Pi 5 companion: mission state machine (`main.py`), MAVLink + frame-time pose interpolation (`mav.py`), cameras, fire mapping, in-flight calibration and spread analysis (`fire_map.py`), OSD, report writer |
| `world/` | Simulated world: Rothermel spread (`rothermel.py`) and wildfire model (`fire_model.py`), thermal camera with its error model (`thermal_render.py`), terrain server for SITL + MAVLink truth monitor + HTTP/WebSocket server (`server.py`), CesiumJS 3D view and phone page (`static/`) |
| `common/` | Geodesy, free terrain / imagery / OSM data access, terrain sampling and ray casting, spread-direction helpers |
| `tools/` | Mission recorder, video maker, phone screenshots, accuracy evaluation (`evaluate.py`), fire-model check, Unreal export / render driver, flame mesh, SITL downloader |
| `unreal/` | Script that runs inside Unreal Editor (scene, sequence, fire, render), fluid material setup, drone model |
| `sitl/` | ArduCopter parameter files (`copter.parm`, `fire_drone.parm`); binaries come from `tools/get_sitl.py` |
| `tests/` | pytest suite |
| `docs/evaluation/` | Accuracy evaluation over 10 fire scenarios (table + overlays) |
| `examples/sample_mission/` | Report files from the recorded mission |
| `media/` | Videos (Git LFS) and README images |
| `run_sim.py` | One-click launcher: SITL + world + brain |

## Moving to the real drone

| Simulation | Real hardware |
|---|---|
| `ArduCopter.elf` SITL | ArduCopter on the H743 (same firmware) |
| `tcp:127.0.0.1:5760` | Pi 5 UART (GPIO14/15, `/dev/ttyAMA0`) to H743 TELEM1/2, `SERIALx_PROTOCOL=2`, `SERIALx_BAUD=921` |
| `SimThermal` | `UVCThermal` (InfiRay P2 Pro / Topdon TC001 over USB) or `MLX90640Thermal` (I²C) |
| `SimRGB` (3D render) | `PiCamera` (Camera Module 3 via picamera2) |
| VTX bridge `/vtx/frame` | `--vtx-display`: fullscreen OSD video to the Pi 5 composite pads or an HDMI-to-AV converter, into the analog VTX |
| Phone page | 5.8 GHz OTG/UVC receiver on the phone; after landing, download the report from the Pi over Wi-Fi |

On the Pi:

```bash
sudo apt install python3-opencv python3-picamera2
pip install pymavlink numpy
python -m brain.main --fc /dev/ttyAMA0 --baud 921600 --thermal uvc --rgb picam --vtx-display
```

Set `MNT1_TYPE=1` with a tilt servo on `SERVO9_FUNCTION=7` (see `sitl/fire_drone.parm`) so the gimbal commands work.
Bench-test with props off first, then fly in an open field with a manual-override pilot, and follow local drone
regulations.

## Limitations

* The fire model is Rothermel surface spread on a grid: no crown fire, no spotting, no fire-atmosphere coupling
  (FARSITE / FlamMap territory). Fuel types come from a simple colour classification of satellite imagery.
* The tilt calibration learned in flight removes most but not all of a camera mounting error; a pre-flight boresight
  calibration is still worth doing on the real drone. A compass yaw error isn't observable from a circular orbit (it
  only rotates the map slightly about the fire).
* Rate of spread is measured over the 2-4 minutes after the first lap; slow fires move only a few metres in that time,
  so expect +-25 % (see the evaluation). Longer surveys measure it better.
* Not flown on hardware yet: the real-hardware drivers (UVC thermal, picamera2, VTX output) are written but untested.
* The Unreal flames are flame cards (emissive, animated); close up they look like what they are.
## Data sources and credits

AWS Terrain Tiles (elevation), Esri World Imagery, © OpenStreetMap contributors (buildings), ArduPilot
(ArduCopter SITL, GPLv3), CesiumJS, Unreal Engine 5 with the NiagaraFluids plugin.
