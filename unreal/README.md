# Unreal Engine 5 render of the mission

The flight, fire physics, thermal analysis and report all come from the normal simulation
(ArduPilot SITL + RPi5 brain). Unreal re-renders the recorded mission offline, in the real place, with
Lumen lighting and volumetric (NiagaraFluids) fire and smoke. Because it renders offline, it works on a
laptop GPU (MX450); the full mission takes about 2 hours (~2 s per frame).

The place comes from one of two sources:
* **With a Cesium ion token** (config.json): Google Photorealistic 3D Tiles via Cesium for Unreal.
* **Without a token**: `tools/export_unreal_world.py` builds the area from free data: AWS Terrain Tiles
  elevation, Esri World Imagery (8k texture over 2.4 km around home + fire, 16 km horizon ring),
  OpenStreetMap buildings with imagery roofs, and low-poly trees on the imagery's tree canopy.

Fire: UE 5.8 ships no Starter Content, so each 30 m cell of the burning area gets a NiagaraFluids
`Grid3D_Gas_Fire` sim, switched on at the cell's first ignition and off after its burn-out by a Niagara
track in the Level Sequence, plus an orange ground-glow light. `unreal/setup_fluid_material.py` and a
CoreRedirect in `DefaultEngine.ini` give the sims their flame/smoke look. The flames themselves are
flame cards along the burning front (`unreal/assets/flame_bunch.glb`, made by `tools/make_flame_mesh.py`):
one bunch per fire-model emitter, shown while it burns, with flame length from the fire's intensity
(1.5–6 m; ×1.8 and lifted into the crowns in forest, where torching trees carry the visible flame). They use
an unlit additive material with scrolling noise, built by `flame_material()` in `fire_recon_ue.py`.
The project needs Lumen + Mesh Distance Fields (`r.GenerateMeshDistanceFields=True`); without distance
fields the fluid templates fail to compile and render nothing.

## One-time setup (≈ 1–3 h, mostly downloading)

1. **Epic Games Launcher**: https://store.epicgames.com/download. Install it and sign in (free Epic account).
2. **Unreal Engine 5**: Launcher → *Unreal Engine* → *Library* → **+** next to *Engine Versions* → newest 5.x → **Options**:
   untick Android / iOS / Linux / *Editor symbols for debugging* → Install (≈ 30–60 GB).
3. **Project**: `C:\Users\<you>\Unreal Projects\FireRecon\FireRecon.uproject` (made from the Blank template; it is
   kept out of `Documents` because Windows *Controlled folder access* blocks writes there). Its
   `Config\DefaultEngine.ini` needs `r.GenerateMeshDistanceFields=True`, `r.DynamicGlobalIlluminationMethod=1`,
   `r.ReflectionMethod=1` (the New Project wizard adds these; a hand-copied template does not).
4. **Cesium for Unreal** (free, Apache-2.0): unzip `CesiumForUnreal-58-v<version>.zip` from
   https://github.com/CesiumGS/cesium-unreal/releases into the project's `Plugins` folder
   (or Launcher → *Fab* → "Cesium for Unreal" → **Install to Engine**).
5. *(optional)* **Cesium ion token** for Google's 3D city: https://ion.cesium.com/signup → *Access Tokens* →
   copy the Default token → paste into `config.json` → `"cesium_ion_token"`. Without it the free-data world is used.

Check everything:
```powershell
.venv\Scripts\python.exe tools\unreal_render.py --check
```

## Render

```powershell
.venv\Scripts\python.exe tools\unreal_render.py --range 0:150
```
This renders a 5-second test first. Look at the frames in `recordings\<session>\unreal_test\`.
Then render the full mission (takes hours on an MX450, so leave it overnight):
```powershell
.venv\Scripts\python.exe tools\unreal_render.py
```
When it finishes, the final video (with telemetry, analysis, VTX picture-in-picture, report and phone
screens) is written to `videos\fire_recon_mission_<session>_unreal.mp4`.

Progress / errors: `unreal\fire_recon_ue.log`.

## How it fits together

| File | Role |
|---|---|
| `tools/record_mission.py` | flies a full mission, records telemetry, camera schedule, fire timeline |
| `tools/export_unreal.py` | converts it into per-frame drone pose, camera and fire keys (`unreal_mission.json`) |
| `tools/export_unreal_world.py` | (no token) terrain, imagery, OSM buildings and trees as `.glb` files (`unreal_world/`) |
| `unreal/setup_fluid_material.py` | brighter-flame / darker-smoke material for the NiagaraFluids sims |
| `unreal/fire_recon_ue.py` | runs inside Unreal: Cesium georeference + Google 3D tiles + sun, traces the real ground, places drone / fire / smoke / burn scars, builds the Level Sequence, renders with Movie Render Queue |
| `tools/unreal_render.py` | checks setup, enables plugins, runs Unreal, then builds the MP4 |
| `tools/make_video.py` | overlays and final edit (uses Unreal frames when present) |
