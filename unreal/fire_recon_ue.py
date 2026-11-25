"""Fire-Recon mission -> Unreal Engine 5 cinematic render.

Runs INSIDE the Unreal Editor (Python Editor Script Plugin) as a project start-up script
(DefaultEngine.ini -> PythonScriptPluginSettings -> StartupScripts). tools/unreal_render.py starts the editor with
FIRESIM_UE_MISSION=<unreal_mission.json>, FIRESIM_UE_OUT=<output dir>, FIRESIM_UE_RANGE=[first:last]; without
FIRESIM_UE_MISSION the script does nothing, so the project still opens normally.
(-ExecutePythonScript is not used: the editor quits as soon as that script returns, before the tick-driven job runs.)

What it does (step by step, across editor ticks so Cesium tiles can stream in):
  1. new level with Cesium for Unreal: georeference at the take-off point, Google Photorealistic 3D Tiles
     (Cesium ion asset 2275207), CesiumSunSky set to the mission date/time, height fog
  2. waits for tiles around home / the fire, then line-traces the real photogrammetry surface
  3. spawns the drone, fire (Starter Content P_Fire / P_Smoke + glow lights), burn-scar decals, cine camera
  4. builds a Level Sequence with every frame keyed from the recorded ArduPilot flight
  5. renders it with Movie Render Queue to JPG frames (1280x720) and quits
"""
import json
import math
import os
import random
import sys
import time
import traceback

import unreal

# ------------------------------------------------------------------ settings
GOOGLE_3D_TILES_ION_ASSET = 2275207
DRONE_YAW_OFFSET = 0.0         # calibrate if the imported drone faces the wrong way
DRONE_SCALE = 1.6
FIRE_PS = "/Game/StarterContent/Particles/P_Fire"
SMOKE_PS = "/Game/StarterContent/Particles/P_Smoke"
# UE 5.8 no longer ships Starter Content; the engine's NiagaraFluids plugin has volumetric gas sims instead
FLUID_FIRE = "/NiagaraFluids/Templates/Gas/3D/Systems/Grid3D_Gas_Fire"
FLUID_SMOKE = "/NiagaraFluids/Templates/Gas/3D/Systems/Grid3D_Gas_Smoke"
FIRE_CLUSTER_M = 30.0          # one fluid fire per 30 m cell of the burning area (49 cells, <= 24 burning at once)
FIRE_SCALE = 7.0               # actor scale: template domain 2x2x4 m -> 14x14x28 m per cell
FIRE_RES = 48                  # fluid grid cells along the longest axis (MX450 has 2 GB of VRAM)
FIRE_DOMAIN_CM = (200.0, 200.0, 500.0)  # template is 200x200x400: a taller domain lets the smoke rise as a plume
FIRE_LINGER_FRAMES = 150       # keep a cell's sim alive 5 s after burn-out so its smoke dissipates naturally
FIRE_GLOW_CD = 60000.0         # ground-glow point light per burning cell (candela at full intensity)
FIRE_CANOPY_LIFT_CM = 550.0    # forest cells: fire sim base in the crowns (exported trees are ~6-11 m tall)
SMOKE_SCALE = 0.0              # extra Grid3D_Gas_Smoke plume (0 = off: the template emits at a fixed spot; the
SMOKE_RES = 96                 # fire cells' own smoke reads better)
# Per-component volume-material swap (None = off). The flame/smoke look is set project-wide instead: see
# unreal/setup_fluid_material.py + the CoreRedirect that tools/unreal_render.py adds to DefaultEngine.ini.
FIRE_MATERIAL = None
ROOT_PKG = "/Game/FireRecon"
# fresh asset names every run: overwriting a map/sequence that is loaded (or left half-saved by a crash) fails
RUN_TAG = time.strftime("%Y%m%d_%H%M%S")
LEVEL_PATH = ROOT_PKG + "/Maps/Mission_" + RUN_TAG
SEQ_NAME = "MissionSequence_" + RUN_TAG
RES = (1280, 720)
TEMPORAL_SAMPLES = 2          # anti-aliasing + motion blur quality (render time scales with this)
EXPOSURE_EV100 = (13.0, 15.0)  # sunny-afternoon auto-exposure range
WARMUP_FRAMES = 120            # let Cesium stream tiles before the first frame
TILE_WAIT_TICKS = 2400         # max editor ticks to wait for tiles at each location
SETTLE_TICKS = 300             # editor ticks between building the level and rendering (Niagara compiles)
RENDER_CVARS = {"r.HeterogeneousVolumes.MaxTraceDistance": 300000.0,       # fluids visible up to 3 km away
                "r.HeterogeneousVolumes.MaxShadowTraceDistance": 300000.0}

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(HERE, "fire_recon_ue.log")


def log(msg):
    line = time.strftime("%H:%M:%S ") + str(msg)
    unreal.log("[FireRecon] " + line)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def args():
    a = [x for x in sys.argv[1:] if x.strip()]
    if not a and os.environ.get("FIRESIM_UE_MISSION"):
        a = [x for x in (os.environ["FIRESIM_UE_MISSION"], os.environ.get("FIRESIM_UE_OUT", ""),
                         os.environ.get("FIRESIM_UE_RANGE", "")) if x]
    if len(a) < 2:
        raise RuntimeError("usage: fire_recon_ue.py <unreal_mission.json> <output_dir> [first:last]")
    rng = None
    if len(a) > 2 and ":" in a[2]:
        s, e = a[2].split(":")
        rng = (int(s), int(e))
    return a[0], a[1], rng


# ------------------------------------------------------------------ small API helpers (cover UE 5.x differences)
def editor_world():
    try:
        return unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    except Exception:
        return unreal.EditorLevelLibrary.get_editor_world()


def spawn(cls, loc=(0, 0, 0), rot=(0, 0, 0), label=None):
    sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    a = sub.spawn_actor_from_class(cls, unreal.Vector(*loc), unreal.Rotator(rot[0], rot[1], rot[2]))
    if label:
        a.set_actor_label(label)
    return a


def set_viewport(loc, rot):
    try:
        unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).set_level_viewport_camera_info(
            unreal.Vector(*loc), unreal.Rotator(*rot))
    except Exception:
        unreal.EditorLevelLibrary.set_level_viewport_camera_info(unreal.Vector(*loc), unreal.Rotator(*rot))


def trace_z(x, y, top=150000.0, bottom=-150000.0):
    """Highest blocking surface (Cesium photogrammetry has collision) at Unreal x, y (cm)."""
    res = unreal.SystemLibrary.line_trace_single(
        editor_world(), unreal.Vector(x, y, top), unreal.Vector(x, y, bottom),
        unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, True, [], unreal.DrawDebugTrace.NONE, True)
    hit = res[-1] if isinstance(res, tuple) else res
    if hit is None:
        return None
    try:
        parts = unreal.GameplayStatics.break_hit_result(hit)
        blocking, loc = parts[0], parts[4]
        return float(loc.z) if blocking else None
    except Exception:
        t = hit.to_tuple()
        return float(t[4].z) if t[0] else None


def channels(section):
    for getter in ("get_all_channels",):
        if hasattr(section, getter):
            try:
                ch = getattr(section, getter)()
                if ch:
                    return list(ch)
            except Exception:
                pass
    for typ in ("MovieSceneScriptingDoubleChannel", "MovieSceneScriptingFloatChannel", "MovieSceneScriptingBoolChannel"):
        if hasattr(unreal, typ):
            try:
                ch = section.get_channels_by_type(getattr(unreal, typ))
                if ch:
                    return list(ch)
            except Exception:
                pass
    return list(unreal.MovieSceneSectionExtensions.get_all_channels(section))


def key(ch, frame, value, constant=False):
    """Key at a display-rate frame (the default time unit). Bool channels take no interpolation argument."""
    fn = unreal.FrameNumber(int(frame))
    if isinstance(value, bool):
        ch.add_key(fn, value)
        return
    try:
        ch.add_key(fn, float(value), interpolation=(unreal.MovieSceneKeyInterpolation.CONSTANT if constant
                                                    else unreal.MovieSceneKeyInterpolation.LINEAR))
    except (TypeError, AttributeError):
        ch.add_key(fn, float(value))


def add_track(owner, cls):
    if hasattr(owner, "add_track"):
        return owner.add_track(cls)
    return owner.add_master_track(cls)


def load_fx(path):
    if not unreal.EditorAssetLibrary.does_asset_exist(path):
        unreal.AssetRegistryHelpers.get_asset_registry().scan_paths_synchronous([path.rsplit("/", 1)[0]], True)
    return unreal.EditorAssetLibrary.load_asset(path) if unreal.EditorAssetLibrary.does_asset_exist(path) else None


def niagara_comp(actor):
    return actor.get_component_by_class(unreal.NiagaraComponent)


def set_fx_params(nc, params, label=""):
    for name, val in params.items():
        try:
            if isinstance(val, bool):
                nc.set_variable_bool(name, val)
            elif isinstance(val, int):
                nc.set_variable_int(name, val)
            elif isinstance(val, float):
                nc.set_variable_float(name, val)
            elif isinstance(val, (tuple, list)):
                nc.set_variable_vec3(name, unreal.Vector(*val))
            elif isinstance(val, unreal.StaticMesh):
                unreal.NiagaraFunctionLibrary.override_system_user_variable_static_mesh(nc, name, val)
            elif isinstance(val, unreal.Actor):
                nc.set_variable_actor(name, val)
            else:
                nc.set_variable_object(name, val)
        except Exception as e:
            log(f"{label} niagara param {name}: {e}")


def spawn_fx(system, loc, label, scale=1.0, params=None):
    a = spawn(unreal.NiagaraActor, loc, label=label)
    nc = niagara_comp(a)
    nc.set_asset(system)
    if scale != 1.0:
        a.set_actor_scale3d(unreal.Vector(scale, scale, scale))
    set_fx_params(nc, params or {}, label)
    return a, nc


FLUID_VOLUME_MATERIAL = "/NiagaraFluids/Materials/Grid3D/M_3DGas_Base"


def fluid_material(name, fire_gain=1.0, albedo=(1.0, 1.0, 1.0), extinction=1.0):
    """Copy of the NiagaraFluids volume material with its outputs scaled.

    The fluid emitters drive FireGain / Smoke Color / ... on this material every frame from inside the Niagara
    system, so instance parameters get overwritten. Multiplying the material's own outputs instead survives that:
    the flames get bright enough to read in full sunlight, and the smoke gets a darker, browner wildfire albedo.
    """
    path = ROOT_PKG + "/FX/" + name
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        return unreal.EditorAssetLibrary.load_asset(path)
    mat = unreal.EditorAssetLibrary.duplicate_asset(FLUID_VOLUME_MATERIAL, path)
    mel, MP = unreal.MaterialEditingLibrary, unreal.MaterialProperty
    for k, (prop, mul) in enumerate(((MP.MP_EMISSIVE_COLOR, (fire_gain,) * 3), (MP.MP_BASE_COLOR, albedo),
                                     (MP.MP_SUBSURFACE_COLOR, (extinction,) * 3))):
        if all(abs(m - 1.0) < 1e-6 for m in mul):
            continue
        node = mel.get_material_property_input_node(mat, prop)
        if node is None:
            log(f"{name}: nothing connected to {prop}")
            continue
        out = mel.get_material_property_input_node_output_name(mat, prop)
        mult = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, 600, 200 * k)
        const = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, 400, 200 * k + 80)
        const.set_editor_property("constant", unreal.LinearColor(mul[0], mul[1], mul[2], 1.0))
        mel.connect_material_expressions(node, out or "", mult, "A")
        mel.connect_material_expressions(const, "", mult, "B")
        mel.connect_material_property(mult, "", prop)
    mel.recompile_material(mat)
    unreal.EditorAssetLibrary.save_asset(path)
    log(f"material {name}: fire x{fire_gain}, albedo {albedo}, extinction x{extinction}")
    return mat


FLAME_GLOW = 15000.0    # flame card emissive (cd/m2-like; real flames are ~1e4-1e5, the daylight sky ~5e3-1e4)


def flame_material(name="M_FlameCard", glow=FLAME_GLOW):
    """Flame card material: unlit, additive, two-sided. Yellow-white base fading to orange-red tips, shaped by
    a soft flame silhouette and rising, flickering turbulence noise (seeded per actor by its world position)."""
    path = ROOT_PKG + "/FX/" + name
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        return unreal.EditorAssetLibrary.load_asset(path)
    mel, MP = unreal.MaterialEditingLibrary, unreal.MaterialProperty
    mat = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, ROOT_PKG + "/FX", unreal.Material,
                                                                  unreal.MaterialFactoryNew())
    mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_ADDITIVE)
    mat.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
    mat.set_editor_property("two_sided", True)
    X = unreal
    nx = [0]

    def node(cls, **props):
        nx[0] += 1
        e = mel.create_material_expression(mat, cls, -1600 + 160 * (nx[0] % 10), 140 * (nx[0] // 10))
        for k, v in props.items():
            e.set_editor_property(k, v)
        return e

    def link(a, b, pin="", out=""):
        mel.connect_material_expressions(a, out, b, pin)

    uv = node(X.MaterialExpressionTextureCoordinate)
    u = node(X.MaterialExpressionComponentMask, r=True, g=False, b=False, a=False)
    v = node(X.MaterialExpressionComponentMask, r=False, g=True, b=False, a=False)
    link(uv, u, ""); link(uv, v, "")
    h = v                                     # imported card: V runs 0 at the base -> 1 at the top
    # rising turbulence: noise at (3u, 2.5h - 1.6 t, per-actor seed)
    tm = node(X.MaterialExpressionTime)
    scroll = node(X.MaterialExpressionMultiply, const_b=2.8); link(tm, scroll, "A")
    hs = node(X.MaterialExpressionMultiply, const_b=4.5); link(h, hs, "A")
    py = node(X.MaterialExpressionSubtract); link(hs, py, "A"); link(scroll, py, "B")
    us = node(X.MaterialExpressionMultiply, const_b=6.0); link(u, us, "A")
    op = node(X.MaterialExpressionObjectPositionWS)
    seed = node(X.MaterialExpressionComponentMask, r=True, g=False, b=False, a=False); link(op, seed, "")
    seeds = node(X.MaterialExpressionMultiply, const_b=0.0137); link(seed, seeds, "A")
    p2 = node(X.MaterialExpressionAppendVector); link(us, p2, "A"); link(py, p2, "B")
    p3 = node(X.MaterialExpressionAppendVector); link(p2, p3, "A"); link(seeds, p3, "B")
    nz = node(X.MaterialExpressionNoise, scale=1.0, levels=4, output_min=0.0, output_max=1.0, turbulence=True)
    link(p3, nz, "Position")
    # silhouette: (1 - (2u-1)^2) * (1-h)^0.8
    x2 = node(X.MaterialExpressionMultiply, const_b=2.0); link(u, x2, "A")
    xc = node(X.MaterialExpressionSubtract, const_b=1.0); link(x2, xc, "A")
    xx = node(X.MaterialExpressionMultiply); link(xc, xx, "A"); link(xc, xx, "B")
    wdt = node(X.MaterialExpressionOneMinus); link(xx, wdt, "")
    oh = node(X.MaterialExpressionOneMinus); link(h, oh, "")
    tap = node(X.MaterialExpressionPower, const_exponent=0.8); link(oh, tap, "Base")
    shape = node(X.MaterialExpressionMultiply); link(wdt, shape, "A"); link(tap, shape, "B")
    # density = saturate((shape * noise * 2.6 - 0.9 h - 0.35) * 2.5): noise cuts the card into flame tongues
    sn = node(X.MaterialExpressionMultiply); link(shape, sn, "A"); link(nz, sn, "B")
    s18 = node(X.MaterialExpressionMultiply, const_b=2.6); link(sn, s18, "A")
    h6 = node(X.MaterialExpressionMultiply, const_b=0.9); link(h, h6, "A")
    d1 = node(X.MaterialExpressionSubtract); link(s18, d1, "A"); link(h6, d1, "B")
    d1b = node(X.MaterialExpressionSubtract, const_b=0.35); link(d1, d1b, "A")
    d2 = node(X.MaterialExpressionMultiply, const_b=2.5); link(d1b, d2, "A")
    dens = node(X.MaterialExpressionSaturate); link(d2, dens, "")
    # colour: deep orange-red (thin, cooler) -> yellow-white (dense core)
    c_out = node(X.MaterialExpressionConstant3Vector, constant=unreal.LinearColor(1.0, 0.09, 0.005, 1))
    c_in = node(X.MaterialExpressionConstant3Vector, constant=unreal.LinearColor(1.0, 0.34, 0.05, 1))
    col = node(X.MaterialExpressionLinearInterpolate); link(c_out, col, "A"); link(c_in, col, "B"); link(dens, col, "Alpha")
    lum = node(X.MaterialExpressionMultiply); link(col, lum, "A"); link(dens, lum, "B")
    gp = node(X.MaterialExpressionScalarParameter, parameter_name="FlameGlow", default_value=glow)
    em = node(X.MaterialExpressionMultiply); link(lum, em, "A"); link(gp, em, "B")
    mel.connect_material_property(em, "", MP.MP_EMISSIVE_COLOR)
    mel.recompile_material(mat)
    unreal.EditorAssetLibrary.save_asset(path)
    log(f"material {name}: flame cards, glow {glow}")
    return mat


def flame_instance(base, name, glow):
    path = ROOT_PKG + "/FX/" + name
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        mi = unreal.EditorAssetLibrary.load_asset(path)
    else:
        mi = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, ROOT_PKG + "/FX", unreal.MaterialInstanceConstant,
                                                                     unreal.MaterialInstanceConstantFactoryNew())
    unreal.MaterialEditingLibrary.set_material_instance_parent(mi, base)
    unreal.MaterialEditingLibrary.set_material_instance_scalar_parameter_value(mi, "FlameGlow", glow)
    unreal.EditorAssetLibrary.save_asset(path)
    return mi


def override_volume_material(nc, mat, label=""):
    """Swap the fluid volume material on a Niagara component (renderer override); returns slots changed."""
    done = 0
    for i in range(nc.get_num_materials()):
        m = nc.get_material(i)
        base = m.get_base_material() if m else None
        if base and base.get_path_name().startswith(FLUID_VOLUME_MATERIAL):
            nc.set_material(i, mat)
            done += 1
    if not done:
        names = [nc.get_material(i).get_path_name() if nc.get_material(i) else None for i in range(nc.get_num_materials())]
        log(f"{label}: no fluid volume material slot found in {names}")
    return done


def get_fx_param(nc, getter, name):
    v = getattr(nc, getter)(name)
    return v[0] if isinstance(v, tuple) else v  # UE 5.8 returns (value, found)


def fx_info(nc):
    out = []
    for name, getter in (("WorldSpaceSize", "get_variable_vec3"), ("ResolutionMaxAxis", "get_variable_int"),
                         ("EmitPosition", "get_variable_vec3")):
        try:
            v = get_fx_param(nc, getter, name)
            out.append(f"{name}=" + (f"({v.x:.0f}, {v.y:.0f}, {v.z:.0f})" if hasattr(v, "x") else str(v)))
        except Exception as e:
            out.append(f"{name}: {e}")
    return ", ".join(out)


def unwrap(vals):
    out, prev = [], None
    for v in vals:
        if prev is not None:
            while v - prev > 180:
                v -= 360
            while v - prev < -180:
                v += 360
        out.append(v)
        prev = v
    return out


def look_rot(le, ln, lu):
    """Rotator for an ENU look direction (Unreal: +X east, +Y south, +Z up)."""
    yaw = math.degrees(math.atan2(-ln, le))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, lu))))
    return pitch, yaw


# ------------------------------------------------------------------ job (state machine driven by editor ticks)
class Job:
    def __init__(self):
        self.mission_path, self.out_dir, self.range = args()
        self.M = json.load(open(self.mission_path, encoding="utf-8"))
        cfg_path = os.path.join(os.path.dirname(self.mission_path), "world_config.json")
        self.cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.exists(cfg_path) else {}
        self.token = self.cfg.get("cesium_ion_token") or os.environ.get("CESIUM_ION_TOKEN", "")
        self.stage, self.ticks, self.handle = "setup", 0, None
        self.busy = False
        self.z = {}
        self.material_swaps = []  # (niagara component, material, label) applied once the systems are running
        self.pie_swaps = {}       # actor label -> material, re-applied inside Movie Render Queue's play session
        log(f"mission {self.mission_path}: {self.M['n_frames']} frames, {len(self.M['emitters'])} fire emitters")

    def start(self):
        # The level is created here, outside the tick callback: new_level() pumps Slate ticks itself, and
        # doing it inside the callback re-entered the callback and crashed the editor.
        try:
            self.new_level()
        except Exception:
            log("ERROR creating the level\n" + traceback.format_exc())
            if os.environ.get("FIRESIM_UE_QUIT", "1") == "1":
                unreal.SystemLibrary.quit_editor()
            return
        self.handle = unreal.register_slate_post_tick_callback(self.tick)

    def stop(self):
        if self.handle is not None:
            unreal.unregister_slate_post_tick_callback(self.handle)
            self.handle = None

    def tick(self, dt):
        if self.busy:  # editor calls (asset import, saving, ...) can tick Slate while a stage is running
            return
        self.busy = True
        try:
            self.ticks += 1
            getattr(self, "st_" + self.stage)()
        except Exception:
            log("ERROR in stage " + self.stage + "\n" + traceback.format_exc())
            self.stop()
            if os.environ.get("FIRESIM_UE_QUIT", "1") == "1":
                unreal.SystemLibrary.quit_editor()
        finally:
            self.busy = False

    def new_level(self):
        if unreal.EditorAssetLibrary.does_asset_exist(LEVEL_PATH):
            unreal.EditorAssetLibrary.delete_asset(LEVEL_PATH)
        ok = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).new_level(LEVEL_PATH)
        w = editor_world()
        if not ok or w is None or w.get_name() != LEVEL_PATH.rsplit("/", 1)[-1]:
            raise RuntimeError(f"new_level({LEVEL_PATH}) failed (editor world is {w.get_name() if w else None})")
        log(f"new level {LEVEL_PATH}")

    def save_level(self):
        ok = unreal.EditorLoadingAndSavingUtils.save_map(editor_world(), LEVEL_PATH)
        log(f"level saved to {LEVEL_PATH}: {ok}")
        if not ok:
            raise RuntimeError("could not save the level (needed by Movie Render Queue)")

    def goto(self, stage):
        log(f"-> {stage}")
        self.stage, self.ticks = stage, 0

    # ---------------------------------------------------------------- 1. scene
    def st_setup(self):
        no_tiles = os.environ.get("FIRESIM_UE_NOTILES") == "1"
        if not self.token and not no_tiles:
            raise RuntimeError("No Cesium ion token: put it in config.json -> cesium_ion_token")
        o = self.M["origin"]
        geo = spawn(unreal.CesiumGeoreference, label="CesiumGeoreference")
        # Cesium actors look up the georeference tagged DEFAULT_GEOREFERENCE; without the tag Cesium creates its
        # own default one (Denver, USA) and the sun / tiles get placed relative to that instead of the mission.
        geo.set_editor_property("tags", [unreal.Name("DEFAULT_GEOREFERENCE")])
        try:
            geo.set_origin_longitude_latitude_height(unreal.Vector(o["lon"], o["lat"], o["alt_dem"]))
        except Exception:
            geo.set_editor_property("origin_latitude", o["lat"])
            geo.set_editor_property("origin_longitude", o["lon"])
            geo.set_editor_property("origin_height", o["alt_dem"])
        self.geo = geo
        self.tileset = None
        world_dir = os.environ.get("FIRESIM_UE_WORLD", "")
        if no_tiles and world_dir and os.path.isdir(world_dir):
            # no Cesium ion token: real terrain + imagery + OSM buildings + trees exported from free data
            self.build_world(world_dir)
        elif no_tiles:
            # pipeline test without a Cesium ion token: flat ground instead of the Google 3D city
            log("TEST MODE: no 3D tiles, flat ground")
            plane = unreal.EditorAssetLibrary.load_asset("/Engine/BasicShapes/Plane")
            g = spawn(unreal.StaticMeshActor, (0, 0, 0), label="TestGround")
            g.static_mesh_component.set_static_mesh(plane)
            g.set_actor_scale3d(unreal.Vector(3000, 3000, 1))
        else:
            ts = spawn(unreal.Cesium3DTileset, label="Google Photorealistic 3D Tiles")
            try:
                ts.set_georeference(geo)
            except Exception as e:
                log(f"tileset georeference: {e}")
            ts.set_editor_property("tileset_source", unreal.TilesetSource.FROM_CESIUM_ION)
            ts.set_editor_property("ion_asset_id", GOOGLE_3D_TILES_ION_ASSET)
            ts.set_editor_property("ion_access_token", self.token)
            for prop, val in (("maximum_screen_space_error", 8.0), ("create_physics_meshes", True),
                              ("maximum_cached_bytes", 512 * 1024 * 1024)):
                try:
                    ts.set_editor_property(prop, val)
                except Exception as e:
                    log(f"tileset property {prop}: {e}")
            self.tileset = ts
        sun = spawn(unreal.CesiumSunSky, label="CesiumSunSky")  # finds `geo` through the DEFAULT_GEOREFERENCE tag
        for prop, val in (("year", 2026), ("month", 5), ("day", 21), ("solar_time", 16.25), ("time_zone", 5.0),
                          ("use_daylight_saving_time", False)):
            try:
                sun.set_editor_property(prop, val)
            except Exception as e:
                log(f"sun property {prop}: {e}")
        try:
            sun.update_sun()
        except Exception:
            pass
        self.sun = sun
        fog = spawn(unreal.ExponentialHeightFog, label="Haze")
        try:
            c = fog.get_component_by_class(unreal.ExponentialHeightFogComponent)
            c.set_editor_property("fog_density", 0.004)
            c.set_editor_property("enable_volumetric_fog", True)
        except Exception as e:
            log(f"fog: {e}")
        # Exposure clamp for a sunny afternoon (EV100; needs ExtendDefaultLuminanceRange=True in DefaultEngine.ini).
        # Without it the physically-lit CesiumSunSky (~110k lux) blows the whole frame out to white.
        ppv = spawn(unreal.PostProcessVolume, label="Exposure")
        ppv.set_editor_property("unbound", True)
        ps = ppv.get_editor_property("settings")
        for prop, val in (("auto_exposure_method", unreal.AutoExposureMethod.AEM_HISTOGRAM),
                          ("auto_exposure_min_brightness", EXPOSURE_EV100[0]),
                          ("auto_exposure_max_brightness", EXPOSURE_EV100[1]),
                          ("auto_exposure_bias", 0.0), ("auto_exposure_speed_up", 20.0),
                          ("auto_exposure_speed_down", 20.0),
                          ("motion_blur_amount", 0.25)):  # keep the photogrammetry detail readable while moving
            try:
                ps.set_editor_property(prop, val)
                ps.set_editor_property("override_" + prop, True)
            except Exception as e:
                log(f"post process {prop}: {e}")
        ppv.set_editor_property("settings", ps)
        set_viewport((0, 0, 60000), (-89, 0, 0))
        self.goto("wait_home")

    def tiles_ready(self):
        if self.tileset is None:
            return self.ticks > 30
        try:
            p = self.tileset.get_load_progress()
        except Exception:
            p = 100.0 if self.ticks > 600 else 0.0
        if self.ticks % 120 == 0:
            log(f"tiles loading {p:.0f}%")
        return p >= 99.5 and self.ticks > 90

    def st_wait_home(self):
        if self.tiles_ready() or self.ticks > TILE_WAIT_TICKS:
            z = trace_z(0, 0)
            self.z_home = z if z is not None else 0.0
            log(f"ground at home: {self.z_home:.0f} cm (georeference origin = DEM {self.M['origin']['alt_dem']} m)")
            ce, cn = self.M["fire_centroid_en"]
            set_viewport((ce * 100, -cn * 100, self.z_home + 70000), (-89, 0, 0))
            self.goto("wait_fire")

    def st_wait_fire(self):
        if self.tiles_ready() or self.ticks > TILE_WAIT_TICKS:
            miss = 0
            for em in self.M["emitters"]:
                z = trace_z(em["e"] * 100, -em["n"] * 100)
                if z is None:
                    miss += 1
                    z = self.z_home + (em["u_dem"]) * 100
                em["z"] = z
            for s in self.M["scars"]:
                z = trace_z(s[0] * 100, -s[1] * 100)
                s.append(z if z is not None else self.z_home)
            log(f"traced {len(self.M['emitters'])} fire points ({miss} missed), {len(self.M['scars'])} scar cells")
            self.goto("build")

    # ---------------------------------------------------------------- 2. actors + sequence
    def import_drone(self):
        path = ROOT_PKG + "/Drone"
        glb = os.path.join(HERE, "assets", "drone.glb")
        task = unreal.AssetImportTask()
        task.set_editor_property("filename", glb)
        task.set_editor_property("destination_path", path)
        task.set_editor_property("automated", True)
        task.set_editor_property("replace_existing", True)
        task.set_editor_property("save", True)
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
        meshes = [a for a in unreal.EditorAssetLibrary.list_assets(path, recursive=True)
                  if isinstance(unreal.EditorAssetLibrary.load_asset(a), unreal.StaticMesh)]
        if not meshes:
            raise RuntimeError("drone.glb import produced no StaticMesh")
        return unreal.EditorAssetLibrary.load_asset(meshes[0])

    def import_glb(self, path, dest):
        """Import a .glb once (re-used on later runs); returns its static meshes."""
        def meshes():
            if not unreal.EditorAssetLibrary.does_directory_exist(dest):
                return []
            return [unreal.EditorAssetLibrary.load_asset(a) for a in unreal.EditorAssetLibrary.list_assets(dest, recursive=True)
                    if isinstance(unreal.EditorAssetLibrary.load_asset(a), unreal.StaticMesh)]
        found = meshes()
        stamp = f"{os.path.getsize(path)}:{int(os.path.getmtime(path))}"
        marker = os.path.join(unreal.Paths.project_saved_dir(), "world_import.json")
        stamps = json.load(open(marker)) if os.path.exists(marker) else {}
        if found and stamps.get(dest) == stamp and os.environ.get("FIRESIM_UE_REIMPORT") != "1":
            return found
        if found:
            unreal.EditorAssetLibrary.delete_directory(dest)  # the .glb changed: import it fresh
        t0 = time.time()
        task = unreal.AssetImportTask()
        task.set_editor_property("filename", path)
        task.set_editor_property("destination_path", dest)
        task.set_editor_property("automated", True)
        task.set_editor_property("replace_existing", True)
        task.set_editor_property("save", True)
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
        found = meshes()
        log(f"imported {os.path.basename(path)}: {len(found)} mesh(es) in {time.time() - t0:.0f} s")
        if found:
            stamps[dest] = stamp
            json.dump(stamps, open(marker, "w"), indent=1)
        return found

    def vertex_color_material(self):
        p = ROOT_PKG + "/M_VertexColorFoliage"
        if unreal.EditorAssetLibrary.does_asset_exist(p):
            return unreal.EditorAssetLibrary.load_asset(p)
        mel = unreal.MaterialEditingLibrary
        mat = unreal.AssetToolsHelpers.get_asset_tools().create_asset("M_VertexColorFoliage", ROOT_PKG, unreal.Material,
                                                                      unreal.MaterialFactoryNew())
        mat.set_editor_property("two_sided", True)
        vc = mel.create_material_expression(mat, unreal.MaterialExpressionVertexColor, -400, 0)
        mel.connect_material_property(vc, "", unreal.MaterialProperty.MP_BASE_COLOR)
        for k, (prop, v) in enumerate(((unreal.MaterialProperty.MP_ROUGHNESS, 0.95),
                                       (unreal.MaterialProperty.MP_SPECULAR, 0.25))):
            c = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -400, 200 + 100 * k)
            c.set_editor_property("r", v)
            mel.connect_material_property(c, "", prop)
        mel.recompile_material(mat)
        unreal.EditorAssetLibrary.save_asset(p)
        return mat

    def build_world(self, wdir):
        log(f"WORLD: real terrain / imagery / buildings / trees from {wdir}")
        foliage = self.vertex_color_material()
        files = sorted(f for f in os.listdir(wdir) if f.endswith(".glb"))
        for f in sorted(files, key=lambda f: (not f.startswith("terrain"), f)):
            name = f[:-4]
            dest = ROOT_PKG + "/World/" + name
            for m in self.import_glb(os.path.join(wdir, f), dest):
                if name.startswith("terrain"):
                    bs = m.get_editor_property("body_setup")
                    if bs:
                        bs.set_editor_property("collision_trace_flag", unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
                if name.startswith("trees"):
                    m.set_material(0, foliage)
                unreal.EditorAssetLibrary.save_asset(m.get_path_name())
                a = spawn(unreal.StaticMeshActor, (0, 0, 0), label=name)
                a.static_mesh_component.set_static_mesh(m)
                if not name.startswith("terrain"):
                    a.set_actor_enable_collision(False)  # traces (fire points, home) must hit the ground
            for a in unreal.EditorAssetLibrary.list_assets(dest, recursive=True):
                tex = unreal.EditorAssetLibrary.load_asset(a)
                if isinstance(tex, unreal.Texture2D) and not tex.get_editor_property("never_stream"):
                    tex.set_editor_property("never_stream", True)  # full-res imagery from the first frame
                    unreal.EditorAssetLibrary.save_asset(a)
        log(f"world placed: {', '.join(f[:-4] for f in files)}")

    def scar_material(self):
        p = ROOT_PKG + "/M_BurnScar"
        if unreal.EditorAssetLibrary.does_asset_exist(p):
            return unreal.EditorAssetLibrary.load_asset(p)
        mel = unreal.MaterialEditingLibrary
        mat = unreal.AssetToolsHelpers.get_asset_tools().create_asset("M_BurnScar", ROOT_PKG, unreal.Material,
                                                                      unreal.MaterialFactoryNew())
        mat.set_editor_property("material_domain", unreal.MaterialDomain.MD_DEFERRED_DECAL)
        mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
        col = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -400, 0)
        col.set_editor_property("constant", unreal.LinearColor(0.018, 0.016, 0.014, 1))
        mel.connect_material_property(col, "", unreal.MaterialProperty.MP_BASE_COLOR)
        op = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -400, 200)
        op.set_editor_property("r", 0.88)
        mel.connect_material_property(op, "", unreal.MaterialProperty.MP_OPACITY)
        rough = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -400, 300)
        rough.set_editor_property("r", 1.0)
        mel.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
        mel.recompile_material(mat)
        unreal.EditorAssetLibrary.save_asset(p)
        return mat

    def fire_clusters(self):
        """Group the fire-model emitters into FIRE_CLUSTER_M cells: [(e, n, z_cm, t_on, t_off, members)]."""
        M, C = self.M, FIRE_CLUSTER_M
        cells = {}
        for em in M["emitters"]:
            on = [k[0] for k in em["keys"] if k[1] > 0]
            if not on:
                continue
            t_on = min(on)
            off = [k[0] for k in em["keys"] if k[1] <= 0 and k[0] > t_on]
            cells.setdefault((math.floor(em["e"] / C), math.floor(em["n"] / C)), []).append(
                (em, t_on, max(off) if off else M["n_frames"]))
        out = []
        for mem in cells.values():
            k = len(mem)
            out.append((sum(m[0]["e"] for m in mem) / k, sum(m[0]["n"] for m in mem) / k,
                        min(m[0]["z"] for m in mem), min(m[1] for m in mem), max(m[2] for m in mem), mem))
        return sorted(out, key=lambda c: c[3])

    @staticmethod
    def intensity_at(keys, f):
        v = 0.0
        for fk, inten, _ in keys:
            if fk <= f:
                v = inten
            else:
                break
        return v

    def niagara_lifetime(self, nc, start, end, label):
        """Activate the component at `start` and deactivate at `end` via a Niagara System track (no cost while off)."""
        try:
            nc.set_auto_activate(False)
            b = self.seq.add_possessable(nc)
            trk = add_track(b, unreal.MovieSceneNiagaraSystemTrack)
            sec = trk.add_section()
            sec.set_range(start, end)
            for prop, enum, val in (("section_start_behavior", "NiagaraSystemSpawnSectionStartBehavior", "ACTIVATE"),
                                    ("section_evaluate_behavior", "NiagaraSystemSpawnSectionEvaluateBehavior",
                                     "ACTIVATE_IF_INACTIVE"),
                                    ("section_end_behavior", "NiagaraSystemSpawnSectionEndBehavior", "DEACTIVATE"),
                                    ("age_update_mode", "NiagaraAgeUpdateMode", "TICK_DELTA_TIME")):
                try:
                    sec.set_editor_property(prop, getattr(getattr(unreal, enum), val))
                except Exception as e:
                    if not getattr(self, "_nst_warned", False):
                        log(f"niagara section {prop}: {e}")
            self._nst_warned = True
            return True
        except Exception as e:
            log(f"{label}: Niagara system track failed ({e}) - using visibility instead")
            nc.set_auto_activate(True)
            vis = add_track(self.seq.add_possessable(nc.get_owner()), unreal.MovieSceneVisibilityTrack)
            vis.set_property_name_and_path("bHiddenInGame", "bHiddenInGame")
            vs = vis.add_section()
            vs.set_range(self.f0, self.f1)
            vch = channels(vs)[0]
            key(vch, self.f0, start <= self.f0)
            key(vch, start, True)
            key(vch, end, False)
            return False

    def build_fire_fluids(self, seq, f0, f1, to_ue):
        """Volumetric fire: one NiagaraFluids gas sim per FIRE_CLUSTER_M cell, alive from first ignition in the
        cell until its last cell burns out (+ smoke linger), a ground-glow light per cell, and a smoke plume."""
        self.f0, self.f1 = f0, f1
        fire, smoke = load_fx(FLUID_FIRE), load_fx(FLUID_SMOKE)
        if fire is None:
            log("WARNING: NiagaraFluids plugin content not found - no fire effects")
            return
        if FIRE_MATERIAL:
            self.fire_material = fluid_material(*FIRE_MATERIAL)
        clusters = self.fire_clusters()
        # Where the burning cells are forest, the visible fire is in the crowns (and the 3D trees would hide a
        # ground fire): lift those sims to canopy height.
        canopy = set()
        tpath = os.path.join(os.environ.get("FIRESIM_UE_WORLD", ""), "trees.json")
        if os.path.exists(tpath):
            for t in json.load(open(tpath)):
                canopy.add((math.floor(t[0] / 8), math.floor(t[1] / 8)))
        n_fx, n_crown = 0, 0
        for ci, (e, n, z, t_on, t_off, mem) in enumerate(clusters):
            start, end = max(f0, t_on), min(f1, t_off + FIRE_LINGER_FRAMES)
            if start >= end or t_on >= f1:
                continue
            forest = sum(1 for m in mem if (math.floor(m[0]["e"] / 8), math.floor(m[0]["n"] / 8)) in canopy)
            if forest >= 0.3 * len(mem):
                z += FIRE_CANOPY_LIFT_CM
                n_crown += 1
            loc = to_ue(e, n, z)
            a, nc = spawn_fx(fire, loc, f"FireFX_{ci:02d}", scale=FIRE_SCALE,
                             params={"DirectionalLight1": self.sun, "ResolutionMaxAxis": FIRE_RES,
                                     "WorldSpaceSize": FIRE_DOMAIN_CM})
            a.set_actor_rotation(unreal.Rotator(0, 0, (ci * 67) % 360), False)  # vary the look between cells
            if FIRE_MATERIAL:
                self.material_swaps.append((nc, self.fire_material, a.get_actor_label()))
            self.niagara_lifetime(nc, start, end, a.get_actor_label())
            n_fx += 1
            # ground glow, following the summed intensity of the burning cells
            la = spawn(unreal.PointLight, (loc[0], loc[1], loc[2] + 400), label=f"FireGlow_{ci:02d}")
            lc = la.point_light_component
            lc.set_light_color(unreal.LinearColor(1.0, 0.42, 0.10, 1))
            lc.set_editor_property("cast_shadows", False)
            lc.set_editor_property("attenuation_radius", FIRE_CLUSTER_M * 100 * 1.6)
            lc.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
            lc.set_editor_property("intensity", 0.0)
            it = add_track(seq.add_possessable(lc), unreal.MovieSceneFloatTrack)
            it.set_property_name_and_path("Intensity", "Intensity")
            isec = it.add_section()
            isec.set_range(f0, f1)
            ich = channels(isec)[0]
            for f in range(max(f0, t_on - 30), min(f1, t_off + 30), 30):
                s = sum(self.intensity_at(m[0]["keys"], f) for m in mem)
                key(ich, f, FIRE_GLOW_CD * min(s, 3.0))
        log(f"fire: {len(clusters)} cells of {FIRE_CLUSTER_M:.0f} m -> {n_fx} fluid fires in frames {f0}-{f1}"
            f" ({n_crown} in the tree crowns)")

        # smoke plume over the fire (darker material, follows the first ignition)
        if smoke is not None and SMOKE_SCALE > 0:
            ce, cn = self.M["fire_centroid_en"]
            zc = min(c[2] for c in clusters)
            first = min(c[3] for c in clusters)
            a, nc = spawn_fx(smoke, to_ue(ce, cn, zc), "SmokePlume", scale=SMOKE_SCALE,
                             params={"DirectionalLight1": self.sun, "ResolutionMaxAxis": SMOKE_RES})
            if FIRE_MATERIAL:
                self.material_swaps.append((nc, self.fire_material, "SmokePlume"))
            self.niagara_lifetime(nc, max(f0, first), f1, "SmokePlume")

    def import_flame_mesh(self):
        dest = ROOT_PKG + "/FlameCard"
        meshes = self.import_glb(os.path.join(HERE, "assets", "flame_bunch.glb"), dest)
        if not meshes:
            raise RuntimeError("flame_bunch.glb import failed (run tools/make_flame_mesh.py)")
        return meshes[0]

    def build_flame_cards(self, seq, f0, f1, to_ue, mat):
        """Visible flames along the burning front: a flame card bunch per fire-model emitter (12 m bin of burning
        cells), shown while it burns, sized from its intensity (flame length ~1.5-6 m: surface fire with torching)."""
        mesh = self.import_flame_mesh()
        n = 0
        rng = random.Random(7)
        # under the 3D canopy a ground-level flame card is hidden by the crowns: in forest bins the visible
        # flames are in the crowns (torching), so lift them to crown height and make them taller
        canopy = set()
        tpath = os.path.join(os.environ.get("FIRESIM_UE_WORLD", ""), "trees.json")
        if os.path.exists(tpath):
            for t in json.load(open(tpath)):
                canopy.add((math.floor(t[0] / 8), math.floor(t[1] / 8)))
        for i, em in enumerate(self.M["emitters"]):
            keys = [k for k in em["keys"]]
            if not any(k[1] > 0 for k in keys):
                continue
            on = [k for k in keys if k[1] > 0]
            if on[0][0] >= f1 or keys[-1][0] < f0 and keys[-1][1] <= 0:
                continue
            crown = (math.floor(em["e"] / 8), math.floor(em["n"] / 8)) in canopy
            z0 = em["z"] + (FIRE_CANOPY_LIFT_CM if crown else -20)
            a = spawn(unreal.StaticMeshActor, to_ue(em["e"], em["n"], z0), (0, rng.uniform(0, 360), 0),
                      label=f"Flames_{i:03d}")
            smc = a.static_mesh_component
            smc.set_static_mesh(mesh)
            smc.set_material(0, mat)
            smc.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
            smc.set_editor_property("cast_shadow", False)
            a.set_actor_enable_collision(False)
            b = seq.add_possessable(a)
            tr = add_track(b, unreal.MovieScene3DTransformTrack).add_section()
            tr.set_range(f0, f1)
            ch = channels(tr)
            vis = add_track(b, unreal.MovieSceneVisibilityTrack)
            vis.set_property_name_and_path("bHiddenInGame", "bHiddenInGame")
            vs = vis.add_section()
            vs.set_range(f0, f1)
            vch = channels(vs)[0]
            loc = to_ue(em["e"], em["n"], z0)
            yaw = rng.uniform(0, 360)
            key(vch, f0, True)
            for fk, inten, size in keys:
                fk = max(f0, min(f1, fk))
                lit = inten > 0
                key(vch, fk, not lit)
                if lit:
                    L = 1.5 + 4.5 * min(1.0, inten)                 # flame length (m): surface fire + torching trees
                    w = max(2.0, min(8.0, 0.8 * size))               # width of the flaming strip in this bin (m)
                    if crown:
                        L, w = L * 1.8, w * 1.3                      # torching crowns: 3-11 m flames above the trees
                    for c, v in zip(ch[:9], (*loc, 0.0, 0.0, yaw, w, w, L)):
                        key(c, fk, v, constant=True)
            n += 1
        log(f"flames: {n} flame-card bunches along the burning front")

    def build_fxlab(self, seq):
        """Look-development render: fire / smoke variants side by side, seen from drone distance then close up."""
        n = 150
        seq.set_playback_start(0)
        seq.set_playback_end(n)
        zg = self.z_home
        fire, smoke = load_fx(FLUID_FIRE), load_fx(FLUID_SMOKE)
        log(f"fxlab: fire={fire is not None} smoke={smoke is not None}")
        light = {"DirectionalLight1": self.sun, "ResolutionMaxAxis": FIRE_RES, "WorldSpaceSize": FIRE_DOMAIN_CM}
        base = flame_material()
        mesh = self.import_flame_mesh()
        variants = [  # label, system, y (cm), fluid actor scale, flame glow (None = no flame cards)
            ("F1_glow6k", fire, -4000, 4.0, 6000.0),
            ("F2_glow15k", fire, 0, 4.0, 15000.0),
            ("F3_glow40k", fire, 4000, 4.0, 40000.0),
            ("S1_cards_only", None, 9000, 0.0, 15000.0),
        ]
        rng = random.Random(3)
        for label, system, y, scale, glow in variants:
            if system is not None:
                a, nc = spawn_fx(system, (0, y, zg), label, scale=scale, params=light)
                log(f"{label}: {fx_info(nc)}")
            if glow:
                mi = flame_instance(base, f"MI_Flame_{int(glow)}", glow)
                for k in range(7):     # a short burning front line, flames 1.5-2.5 m
                    fa = spawn(unreal.StaticMeshActor, (rng.uniform(-150, 150), y - 1200 + 400 * k, zg - 20),
                               (0, rng.uniform(0, 360), 0), label=f"{label}_flame{k}")
                    fa.static_mesh_component.set_static_mesh(mesh)
                    fa.static_mesh_component.set_material(0, mi)
                    fa.static_mesh_component.set_editor_property("cast_shadow", False)
                    w, L = rng.uniform(3, 5), rng.uniform(1.5, 2.5)
                    fa.set_actor_scale3d(unreal.Vector(w, w, L))
        cam = spawn(unreal.CineCameraActor, label="LabCamera")
        cc = cam.get_cine_camera_component()
        fs = cc.get_editor_property("focus_settings")
        fs.set_editor_property("focus_method", unreal.CameraFocusMethod.DISABLE)
        cc.set_editor_property("focus_settings", fs)
        cc.set_editor_property("current_focal_length", 18.0 / math.tan(math.radians(30)))
        cb = seq.add_possessable(cam)
        sec = add_track(cb, unreal.MovieScene3DTransformTrack).add_section()
        sec.set_range(0, n)
        ch = channels(sec)
        # one close shot per variant (60 m out, 25 m up), then the real drone view (150 m out, 80 m up)
        shots = [(f0, (-6000, y, zg + 2500), (0, y, zg + 700)) for f0, (_, _, y, _, _) in zip((0, 25, 50, 75), variants)]
        shots[3] = (75, (-11000, 9000, zg + 4000), (0, 9000, zg + 1500))
        shots.append((100, (-15000, 0, zg + 8000), (0, 0, zg + 500)))
        for f, (x, y, z), (tx, ty, tz) in shots:
            dx, dy, dz = tx - x, ty - y, tz - z
            pitch = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
            yaw = math.degrees(math.atan2(dy, dx))
            for c, v in zip(ch[:6], (x, y, z, 0.0, pitch, yaw)):
                key(c, f, v, constant=True)
        log("fxlab shots: " + ", ".join(f"{f}:{lbl}" for (f, _, _), lbl in
                                        zip(shots, [v[0] for v in variants] + ["drone view"])))
        cut = add_track(seq, unreal.MovieSceneCameraCutTrack)
        cs = cut.add_section()
        cs.set_range(0, n)
        cs.set_camera_binding_id(seq.get_binding_id(cb))
        unreal.EditorAssetLibrary.save_asset(seq.get_path_name())
        self.save_level()
        log("fxlab sequence ready")
        self.goto("settle")

    def st_settle(self):
        """Give Niagara time to compile the fluid systems' GPU scripts before Movie Render Queue starts.

        Volume-material overrides are applied here: a Niagara component only reports its renderer material slots
        once its system instance is running, which happens a few editor ticks after spawning."""
        if self.material_swaps and self.ticks >= 60:
            pending = []
            for nc, mat, label in self.material_swaps:
                self.pie_swaps[label] = mat
                if nc.get_num_materials() == 0:
                    if self.ticks == 60:
                        try:
                            nc.activate(True)
                        except Exception as e:
                            log(f"{label}: activate: {e}")
                    pending.append((nc, mat, label))
                    continue
                log(f"{label}: volume material -> {mat.get_name()} ({override_volume_material(nc, mat, label)} slots)")
            if pending and self.ticks < SETTLE_TICKS:
                self.material_swaps = pending
                return
            for _, _, label in pending:
                log(f"{label}: no material slots in the editor world, will swap inside the render session")
            self.material_swaps = []
            self.save_level()
        if self.ticks >= SETTLE_TICKS and not self.material_swaps:
            self.goto("render")

    def st_build(self):
        M, F = self.M, self.M["frames"]
        n = M["n_frames"]
        f0, f1 = self.range or (0, n)
        to_ue = lambda e, nn, z: (e * 100.0, -nn * 100.0, z)  # noqa: E731

        # sequence
        at = unreal.AssetToolsHelpers.get_asset_tools()
        seq_path = ROOT_PKG + "/" + SEQ_NAME
        if unreal.EditorAssetLibrary.does_asset_exist(seq_path):
            unreal.EditorAssetLibrary.delete_asset(seq_path)
        seq = at.create_asset(SEQ_NAME, ROOT_PKG, unreal.LevelSequence, unreal.LevelSequenceFactoryNew())
        seq.set_display_rate(unreal.FrameRate(M["fps"], 1))
        seq.set_playback_start(f0)
        seq.set_playback_end(f1)
        self.seq = seq
        if os.environ.get("FIRESIM_UE_FXLAB") == "1":
            self.build_fxlab(seq)
            return

        # drone
        mesh = self.import_drone()
        drone = spawn(unreal.StaticMeshActor, label="FireReconDrone")
        drone.static_mesh_component.set_static_mesh(mesh)
        drone.set_actor_scale3d(unreal.Vector(DRONE_SCALE, DRONE_SCALE, DRONE_SCALE))
        drone.static_mesh_component.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
        b = seq.add_possessable(drone)
        sec = add_track(b, unreal.MovieScene3DTransformTrack).add_section()
        sec.set_range(f0, f1)
        ch = channels(sec)
        yaws = unwrap([fr["drone"][3] - 90 + DRONE_YAW_OFFSET for fr in F])
        for i in range(f0, f1):
            e, nn, u, _, pit, rol = F[i]["drone"]
            x, y, z = to_ue(e, nn, self.z_home + u * 100 + 25)
            for c, v in zip(ch[:9], (x, y, z, rol, pit, yaws[i], DRONE_SCALE, DRONE_SCALE, DRONE_SCALE)):
                key(c, i, v)
        log("drone keyed")

        # camera
        cam = spawn(unreal.CineCameraActor, label="MissionCamera")
        cc = cam.get_cine_camera_component()
        fb = cc.get_editor_property("filmback")
        fb.set_editor_property("sensor_width", 36.0)
        fb.set_editor_property("sensor_height", 20.25)
        cc.set_editor_property("filmback", fb)
        fs = cc.get_editor_property("focus_settings")
        fs.set_editor_property("focus_method", unreal.CameraFocusMethod.DISABLE)
        cc.set_editor_property("focus_settings", fs)
        # aerial footage: everything in focus (a small-sensor drone/chase camera has almost no depth of field)
        try:
            cc.set_editor_property("current_aperture", 22.0)
            pps = cc.get_editor_property("post_process_settings")
            pps.set_editor_property("override_depth_of_field_fstop", True)
            pps.set_editor_property("depth_of_field_fstop", 22.0)
            cc.set_editor_property("post_process_settings", pps)
        except Exception as e:
            log(f"depth of field: {e}")
        cb = seq.add_possessable(cam)
        csec = add_track(cb, unreal.MovieScene3DTransformTrack).add_section()
        csec.set_range(f0, f1)
        cch = channels(csec)
        rots = [look_rot(*fr["cam"][3:6]) for fr in F]
        cyaw = unwrap([r[1] for r in rots])
        for i in range(f0, f1):
            ce, cn, cu = F[i]["cam"][:3]
            x, y, z = to_ue(ce, cn, self.z_home + cu * 100)
            for c, v in zip(cch[:6], (x, y, z, 0.0, rots[i][0], cyaw[i])):
                key(c, i, v)
        comp_b = seq.add_possessable(cc)
        ftrack = add_track(comp_b, unreal.MovieSceneFloatTrack)
        ftrack.set_property_name_and_path("CurrentFocalLength", "CurrentFocalLength")
        fsec = ftrack.add_section()
        fsec.set_range(f0, f1)
        fch = channels(fsec)[0]
        last = None
        for i in range(f0, f1):
            fl = 18.0 / math.tan(math.radians(F[i]["hfov"]) / 2)
            if fl != last:
                key(fch, i, fl)
                last = fl
        cut = add_track(seq, unreal.MovieSceneCameraCutTrack)
        csec2 = cut.add_section()
        csec2.set_range(f0, f1)
        try:
            csec2.set_camera_binding_id(seq.get_binding_id(cb))
        except Exception:
            csec2.set_camera_binding_id(cb.get_binding_id())
        log("camera keyed")

        # fire
        fire_ps = unreal.EditorAssetLibrary.load_asset(FIRE_PS) if unreal.EditorAssetLibrary.does_asset_exist(FIRE_PS) else None
        smoke_ps = unreal.EditorAssetLibrary.load_asset(SMOKE_PS) if unreal.EditorAssetLibrary.does_asset_exist(SMOKE_PS) else None
        if fire_ps is None:
            log("Starter Content not found (UE 5.8 has none): volumetric NiagaraFluids fire")
            self.build_fire_fluids(seq, f0, f1, to_ue)
            self.build_flame_cards(seq, f0, f1, to_ue, flame_instance(flame_material(), "MI_Flame_Mission", FLAME_GLOW))
        for k, em in enumerate(M["emitters"] if fire_ps else []):
            if not em["keys"] or max(kk[1] for kk in em["keys"]) <= 0:
                continue
            loc = to_ue(em["e"], em["n"], em["z"])
            acts = []
            if fire_ps:
                fa = spawn(unreal.Emitter, loc, label=f"Fire_{k}")
                fa.set_template(fire_ps)
                acts.append(("fire", fa))
            if smoke_ps and k % 3 == 0:
                sa = spawn(unreal.Emitter, (loc[0], loc[1], loc[2] + 300), label=f"Smoke_{k}")
                sa.set_template(smoke_ps)
                acts.append(("smoke", sa))
            la = spawn(unreal.PointLight, (loc[0], loc[1], loc[2] + 250), label=f"FireGlow_{k}")
            lc = la.point_light_component
            lc.set_light_color(unreal.LinearColor(1.0, 0.45, 0.12, 1))
            lc.set_editor_property("cast_shadows", False)
            lc.set_editor_property("attenuation_radius", 3500.0)
            lc.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
            acts.append(("light", la))
            for kind, a in acts:
                bb = seq.add_possessable(a)
                vis = add_track(bb, unreal.MovieSceneVisibilityTrack)
                vis.set_property_name_and_path("bHiddenInGame", "bHiddenInGame")
                vs = vis.add_section()
                vs.set_range(f0, f1)
                vch = channels(vs)[0]
                if kind != "light":
                    tr = add_track(bb, unreal.MovieScene3DTransformTrack).add_section()
                    tr.set_range(f0, f1)
                    tch = channels(tr)
                else:
                    it = add_track(seq.add_possessable(lc), unreal.MovieSceneFloatTrack)
                    it.set_property_name_and_path("Intensity", "Intensity")
                    isec = it.add_section()
                    isec.set_range(f0, f1)
                    ich = channels(isec)[0]
                key(vch, f0, False)
                for fi, inten, size in em["keys"]:
                    fi = max(f0, min(f1 - 1, fi))
                    on = inten > 0
                    key(vch, fi, on)  # visibility channel: True = visible
                    if kind == "fire" and on:
                        s = max(1.5, size / 3.5) * (0.6 + inten)
                        for c, v in zip(tch[:9], (*loc, 0, 0, 0, s, s, s * 1.3)):
                            key(c, fi, v)
                    elif kind == "smoke" and on:
                        s = 4.0 + 6.0 * inten
                        for c, v in zip(tch[:9], (loc[0], loc[1], loc[2] + 300, 0, 0, 0, s, s, s)):
                            key(c, fi, v)
                    elif kind == "light":
                        key(ich, fi, 60000.0 * inten if on else 0.0)
        log("fire keyed")

        # burn scar decals (appear when each cell first burns)
        mat = self.scar_material()
        cell = M["scar_cell_m"] * 100 * 1.35
        for j, (e, nn, fi, z) in enumerate(M["scars"]):
            d = spawn(unreal.DecalActor, to_ue(e, nn, z + 500), (-90, 0, (j * 47) % 360), label=f"Scar_{j}")
            dc = d.decal
            dc.set_decal_material(mat)
            dc.set_editor_property("decal_size", unreal.Vector(1500, cell / 2, cell / 2))
            bb = seq.add_possessable(d)
            vis = add_track(bb, unreal.MovieSceneVisibilityTrack)
            vis.set_property_name_and_path("bHiddenInGame", "bHiddenInGame")
            vs = vis.add_section()
            vs.set_range(f0, f1)
            vch = channels(vs)[0]
            key(vch, f0, fi <= f0)
            if fi > f0:
                key(vch, fi, True)
        log("scars placed")

        # big smoke column over the fire
        if smoke_ps:
            ce, cn = M["fire_centroid_en"]
            zc = sum(em["z"] for em in M["emitters"]) / max(1, len(M["emitters"]))
            col = spawn(unreal.Emitter, to_ue(ce, cn, zc + 1500), label="SmokeColumn")
            col.set_template(smoke_ps)
            col.set_actor_scale3d(unreal.Vector(25, 25, 35))

        unreal.EditorAssetLibrary.save_asset(seq.get_path_name())
        self.save_level()
        log(f"sequence ready: frames {f0}-{f1}")
        self.goto("settle")

    # ---------------------------------------------------------------- 3. render
    def st_render(self):
        os.makedirs(self.out_dir, exist_ok=True)
        qs = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem)
        q = qs.get_queue()
        for j in list(q.get_jobs()):
            q.delete_job(j)
        job = q.allocate_new_job(unreal.MoviePipelineExecutorJob)
        job.set_editor_property("sequence", unreal.SoftObjectPath(self.seq.get_path_name()))
        job.set_editor_property("map", unreal.SoftObjectPath(LEVEL_PATH))
        c = job.get_configuration()
        out = c.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting)
        out.set_editor_property("output_directory", unreal.DirectoryPath(self.out_dir))
        out.set_editor_property("output_resolution", unreal.IntPoint(*RES))
        out.set_editor_property("file_name_format", "{frame_number}")
        out.set_editor_property("zero_pad_frame_numbers", 5)
        out.set_editor_property("override_existing_output", True)
        c.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase)
        c.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_JPG)
        aa = c.find_or_add_setting_by_class(unreal.MoviePipelineAntiAliasingSetting)
        aa.set_editor_property("spatial_sample_count", 1)
        aa.set_editor_property("temporal_sample_count", TEMPORAL_SAMPLES)
        aa.set_editor_property("engine_warm_up_count", WARMUP_FRAMES)
        try:
            aa.set_editor_property("use_camera_cut_for_warm_up", False)
        except Exception:
            pass
        c.find_or_add_setting_by_class(unreal.MoviePipelineGameOverrideSetting)
        try:  # the fluid sims (heterogeneous volumes) are otherwise not drawn beyond 300 m from the camera
            cv = c.find_or_add_setting_by_class(unreal.MoviePipelineConsoleVariableSetting)
            for name, val in RENDER_CVARS.items():
                try:
                    cv.add_or_update_console_variable(name, val)
                except AttributeError:
                    m = dict(cv.get_editor_property("console_variables"))
                    m[name] = val
                    cv.set_editor_property("console_variables", m)
        except Exception as e:
            log(f"render cvars: {e}")
        self.executor = qs.render_queue_with_executor(unreal.MoviePipelinePIEExecutor)
        self.executor.on_executor_finished_delegate.add_callable_unique(self.done)
        log(f"rendering to {self.out_dir} ...")
        self.goto("rendering")

    def swap_in_pie(self):
        w = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world()
        if w is None:
            if self.ticks % 300 == 0:
                log(f"render session: no game world yet (tick {self.ticks})")
            return
        actors = unreal.GameplayStatics.get_all_actors_of_class(w, unreal.NiagaraActor)
        if not getattr(self, "_pie_logged", False):
            self._pie_logged = True
            log(f"render session world {w.get_name()}: " + ", ".join(
                f"{a.get_actor_label()}={niagara_comp(a).get_num_materials()}" for a in actors))
        for a in actors:
            label = a.get_actor_label()
            mat = self.pie_swaps.get(label)
            nc = niagara_comp(a) if mat else None
            if nc is None or nc.get_num_materials() == 0:
                continue
            n = override_volume_material(nc, mat, label)
            log(f"{label}: volume material -> {mat.get_name()} in the render session ({n} slots)")
            del self.pie_swaps[label]

    def st_rendering(self):
        if self.pie_swaps and self.ticks % 5 == 0:
            self.swap_in_pie()
        if self.ticks % 1800 == 0:
            try:
                n = len([f for f in os.listdir(self.out_dir) if f.endswith((".jpg", ".jpeg"))])
                log(f"rendered {n} frames")
            except Exception:
                pass

    def done(self, executor, success):
        log(f"RENDER FINISHED success={success}")
        open(os.path.join(self.out_dir, "_DONE.txt"), "w").write(str(success))
        self.stop()
        if os.environ.get("FIRESIM_UE_QUIT", "1") == "1":
            unreal.SystemLibrary.quit_editor()


if os.environ.get("FIRESIM_UE_MISSION") or len([x for x in sys.argv[1:] if x.strip()]) >= 2:
    JOB = Job()
    JOB.start()
