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
| [Full mission: Unreal Engine 5 render](media/videos/fire_recon_mission_unreal_engine.mp4) | 3:46 | 5,983 frames, Lumen lighting, NiagaraFluids fire/smoke, real terrain, imagery, buildings, trees |
| [Same mission: live CesiumJS view](media/videos/fire_recon_mission_cesium_browser.mp4) | 3:46 | Real-time renderer used while the simulation runs |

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
| Fire perimeter (GPS polygon) | Each thermal pixel is ray-cast to the terrain using EKF position, yaw and gimbal angle, fused into a 1.5 m georeferenced grid, outer contour extracted |
| Active flame front, hotspots | Latest temperature per cell above 150 °C, local maxima |
| Area, perimeter length | Polygon geometry in a local ENU frame |
| Rate of spread (head and backing) and direction | Perimeter distance per 10° bearing tracked over time with a linear fit, starting after lap 1 |
| Growth rate, fire radiative power | Area slope; Stefan–Boltzmann on the hot pixels |
| Fireline intensity, flame length, suppression guidance | Byram: I = H·w·R, L = 0.0775·I^0.46 |
| Projected perimeter +30 / +60 min | Each vertex advanced by the rate of spread for its bearing |
| Threat to home | Distance, bearing and ETA of the head fire |

Sample output from the recorded mission is in [`examples/sample_mission`](examples/sample_mission):

| Measured by the drone | | Simulator truth |
|---|---|---|
| Burned area | 26,910 m² (2.69 ha) | 31,725 m² |
| Head rate of spread | 8.1 m/min | 13.1 m/min |
| Spread direction | 20° NNE | 45° |
| Perimeter | 710 m | |
| Fireline intensity / flame length | 1,449 kW/m / 2.2 m | |

<p align="center">
  <img src="media/images/mission_report.jpg" width="49%" alt="Mission report">
  <img src="media/images/phone_screens.jpg" width="49%" alt="Phone screens">
</p>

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
buildings, ~10,000 trees placed on the imagery's canopy); fire and smoke are NiagaraFluids volumetric sims switched
on and off per 30 m cell from the fire timeline. Runs on a laptop GPU (MX450): about 6 h for the full mission.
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
| `brain/` | Raspberry Pi 5 companion: mission state machine (`main.py`), MAVLink (`mav.py`), cameras, fire mapping and spread analysis (`fire_map.py`), OSD, report writer |
| `world/` | Simulated world: wildfire model, radiometric thermal renderer, MAVLink truth monitor, HTTP/WebSocket server, CesiumJS 3D view and phone page (`static/`) |
| `common/` | Geodesy, free terrain/imagery/OSM data access, terrain sampling |
| `tools/` | Mission recorder, video maker, phone screenshots, Unreal export and render driver, SITL downloader |
| `unreal/` | Script that runs inside Unreal Editor (scene, sequence, fire, render), fluid material setup, drone model |
| `sitl/` | ArduCopter parameter files (`copter.parm`, `fire_drone.parm`); binaries come from `tools/get_sitl.py` |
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

* The fire model is a calibrated cellular automaton (Rothermel/Anderson-style wind ellipse), not FARSITE.
* ArduPilot SITL flies over flat ground at home altitude; the world and the brain use the real DEM, so keep cruise
  altitude well above nearby hills.
* The live 3D view uses CesiumJS with procedural trees and particle fire so it runs on a 2 GB GPU. In the Unreal
  render the fire reads more like a bright smoke column than distinct flames.

## Data sources and credits

AWS Terrain Tiles (elevation), Esri World Imagery, © OpenStreetMap contributors (buildings), ArduPilot
(ArduCopter SITL, GPLv3), CesiumJS, Unreal Engine 5 with the NiagaraFluids plugin.
