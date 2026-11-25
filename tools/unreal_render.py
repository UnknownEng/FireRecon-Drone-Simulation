"""Render a recorded mission in Unreal Engine 5 and assemble the final video.

    .venv\\Scripts\\python.exe tools\\unreal_render.py                      # latest recording, full render
    .venv\\Scripts\\python.exe tools\\unreal_render.py --range 0:120        # quick test: first 4 seconds
    .venv\\Scripts\\python.exe tools\\unreal_render.py --check              # only check the Unreal setup

Needs: Unreal Engine 5 (Epic Games Launcher), the free "Cesium for Unreal" plugin and the FireRecon project
(default: %USERPROFILE%\\Unreal Projects\\FireRecon). With a Cesium ion token in config.json the mission is
rendered in Google Photorealistic 3D Tiles; without one, in a world built from free data
(tools/export_unreal_world.py: AWS terrain, Esri imagery, OSM buildings, trees).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Not under Documents: Windows "Controlled folder access" blocks writes there on this PC.
DEFAULT_PROJECT = Path.home() / "Unreal Projects" / "FireRecon" / "FireRecon.uproject"
NEEDED_PLUGINS = ["CesiumForUnreal", "MovieRenderPipeline", "PythonScriptPlugin", "EditorScriptingUtilities",
                  "SequencerScripting", "Niagara", "NiagaraFluids"]


def find_engines():
    found = []
    dat = Path(r"C:\ProgramData\Epic\UnrealEngineLauncher\LauncherInstalled.dat")
    if dat.exists():
        for it in json.loads(dat.read_text(encoding="utf-8")).get("InstallationList", []):
            if it.get("AppName", "").startswith("UE_"):
                found.append(Path(it["InstallLocation"]))
    for pat in (r"C:\Program Files\Epic Games\UE_5.*", r"D:\Program Files\Epic Games\UE_5.*", r"D:\Epic Games\UE_5.*"):
        found += [Path(p) for p in glob.glob(pat)]
    engines = []
    for f in dict.fromkeys(found):
        exe = f / "Engine" / "Binaries" / "Win64" / "UnrealEditor.exe"
        if exe.exists():
            engines.append((f.name, f, exe))
    return sorted(engines, key=lambda e: [int(x) if x.isdigit() else 0 for x in e[0].replace("UE_", "").split(".")])


def plugin_names(engine_dir: Path, project: Path | None = None):
    names = set()
    for p in (engine_dir / "Engine" / "Plugins").rglob("*.uplugin"):
        names.add(p.stem)
    if project is not None and (project.parent / "Plugins").exists():
        for p in (project.parent / "Plugins").rglob("*.uplugin"):
            names.add(p.stem)
    return names


def check(project: Path, need_token: bool = True):
    ok = True
    engines = find_engines()
    if not engines:
        print("[x] Unreal Engine 5 not found. Install it from the Epic Games Launcher (Unreal Engine -> Library).")
        return None
    name, edir, exe = engines[-1]
    print(f"[ok] {name}: {exe}")
    have = plugin_names(edir, project)
    for p in NEEDED_PLUGINS:
        if p in have:
            print(f"[ok] plugin {p}")
        elif p == "CesiumForUnreal":
            print("[x] Cesium for Unreal plugin missing: unzip CesiumForUnreal-58-v*.zip (github.com/CesiumGS/"
                  "cesium-unreal/releases) into <project>\\Plugins\\, or Fab -> 'Cesium for Unreal' -> Install to Engine")
            ok = False
        else:
            print(f"[!] plugin {p} not found in engine (will be skipped)")
    if not project.exists():
        print(f"[x] project not found: {project}\n    Create it: Unreal Engine -> Games -> Blank, Blueprint, "
              f"WITH Starter Content, name 'FireRecon' (default folder).")
        ok = False
    elif not (project.parent / "Content" / "StarterContent" / "Particles").exists():
        print("[ok] fire/smoke: volumetric NiagaraFluids sims (engine plugin; UE 5.8 ships no Starter Content)")
    cfg = json.loads((ROOT / "config.json").read_text())
    if not cfg.get("cesium_ion_token"):
        print("[!] no Cesium ion token in config.json -> rendering on free terrain + Esri imagery + OSM buildings + trees"
              " (add a token for Google Photorealistic 3D Tiles)")
        ok = ok and not need_token
    else:
        print("[ok] Cesium ion token present")
    return (exe, have) if ok else None


def add_starter_content(project: Path):
    """Unpack the engine's Starter Content feature pack (P_Fire, P_Smoke, ...) into the project."""
    import shutil
    import tempfile
    engines = find_engines()
    if not engines:
        print("[x] Unreal Engine not found")
        return False
    _, edir, _ = engines[-1]
    pack = edir / "FeaturePacks" / "StarterContent.upack"
    if not pack.exists():
        print(f"[x] {pack} missing: Epic Games Launcher -> Unreal Engine -> Library -> 5.8 (arrow) -> Options -> "
              f"tick 'Starter Content' -> Apply")
        return False
    pak = edir / "Engine" / "Binaries" / "Win64" / "UnrealPak.exe"
    tmp = Path(tempfile.mkdtemp(prefix="starter_"))
    subprocess.run([str(pak), str(pack), "-Extract", str(tmp)], check=True, capture_output=True)
    src = next((p for p in tmp.rglob("StarterContent") if (p / "Particles").is_dir()), None)
    if src is None:
        print("[x] no StarterContent/Particles inside", pack)
        return False
    dst = project.parent / "Content" / "StarterContent"
    shutil.copytree(src, dst, dirs_exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"[ok] Starter Content -> {dst} ({sum(1 for _ in dst.rglob('*.uasset'))} assets)")
    return True


def register_startup_script(project: Path, script: Path):
    """Run unreal/fire_recon_ue.py at editor start-up (it only acts when FIRESIM_UE_MISSION is set)."""
    ini = project.parent / "Config" / "DefaultEngine.ini"
    text = ini.read_text(encoding="utf-8") if ini.exists() else ""
    line = f"+StartupScripts={script.as_posix()}"
    if line in text:
        return
    sect = "[/Script/PythonScriptPlugin.PythonScriptPluginSettings]"
    if sect in text:
        text = text.replace(sect, f"{sect}\n{line}", 1)
    else:
        text = text.rstrip() + f"\n\n{sect}\n{line}\n"
    ini.write_text(text, encoding="utf-8")
    print("[ok] registered start-up script in", ini.name)


FLUID_LOOK = {"FIRESIM_FLUID_GAIN": "1.5", "FIRESIM_FLUID_ALBEDO": "0.17,0.15,0.13", "FIRESIM_FLUID_EXTINCTION": "0.6"}
# Heterogeneous volumes (the fluid sims) stop ray-marching 300 m from the camera by default; the drone views the
# fire from up to ~800 m.
RENDER_CVARS = {"r.HeterogeneousVolumes.MaxTraceDistance": "300000",
                "r.HeterogeneousVolumes.MaxShadowTraceDistance": "300000"}
FLUID_REDIRECT = ('+PackageRedirects=(OldName="/NiagaraFluids/Materials/Grid3D/Instances/MI_3DGas_Base",'
                  'NewName="/Game/FireRecon/FX/MI_3DGas_Base")')


def install_fluid_look(project: Path, exe: Path, look=FLUID_LOOK):
    """Brighter flames / darker smoke for the NiagaraFluids sims (see unreal/setup_fluid_material.py)."""
    marker = project.parent / "Saved" / "fluid_look.json"
    mi = project.parent / "Content" / "FireRecon" / "FX" / "MI_3DGas_Base.uasset"
    if not (mi.exists() and marker.exists() and json.loads(marker.read_text()) == look):
        cmd = exe.with_name("UnrealEditor-Cmd.exe")
        r = subprocess.run([str(cmd), str(project), "-run=pythonscript",
                            f"-script={(ROOT / 'unreal' / 'setup_fluid_material.py').as_posix()}",
                            "-unattended", "-nullrhi", "-nosplash", "-stdout"],
                           env=dict({k: v for k, v in os.environ.items() if not k.startswith("FIRESIM_UE")}, **look),
                           capture_output=True, text=True, errors="replace")
        g, a, e = float(look["FIRESIM_FLUID_GAIN"]), look["FIRESIM_FLUID_ALBEDO"], float(look["FIRESIM_FLUID_EXTINCTION"])
        name = f"M_FluidFire_g{g:g}_a{int(float(a.split(',')[0]) * 100)}_e{e:g}".replace(".", "p")
        if not mi.exists() or not (project.parent / "Content" / "FireRecon" / "FX" / f"{name}.uasset").exists():
            print("[!] fluid fire look not installed (template look will be used):\n" + r.stdout[-1500:])
            return False
        marker.parent.mkdir(exist_ok=True)
        marker.write_text(json.dumps(look))
        print("[ok] fluid fire look:", look)
    ini = project.parent / "Config" / "DefaultEngine.ini"
    text = ini.read_text(encoding="utf-8")
    for k, v in RENDER_CVARS.items():
        if f"{k}=" not in text:
            sect = "[SystemSettings]"
            text = (text.replace(sect, f"{sect}\n{k}={v}", 1) if sect in text
                    else text.rstrip() + f"\n\n{sect}\n{k}={v}\n")
    if FLUID_REDIRECT not in text:
        sect = "[CoreRedirects]"
        text = (text.replace(sect, f"{sect}\n{FLUID_REDIRECT}", 1) if sect in text
                else text.rstrip() + f"\n\n{sect}\n{FLUID_REDIRECT}\n")
        print("[ok] CoreRedirect for the fluid volume material added to", ini.name)
    ini.write_text(text, encoding="utf-8")
    return True


def enable_plugins(project: Path, have: set):
    d = json.loads(project.read_text(encoding="utf-8-sig"))
    plugins = d.setdefault("Plugins", [])
    names = {p["Name"] for p in plugins}
    changed = False
    for p in NEEDED_PLUGINS:
        if p in have and p not in names:
            plugins.append({"Name": p, "Enabled": True})
            changed = True
        for q in plugins:
            if q["Name"] == p and not q.get("Enabled", True):
                q["Enabled"] = True
                changed = True
    if changed:
        project.write_text(json.dumps(d, indent="\t"), encoding="utf-8")
        print("[ok] enabled plugins in", project.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", nargs="?", default=None)
    ap.add_argument("--project", default=str(DEFAULT_PROJECT))
    ap.add_argument("--range", default="", help="frames first:last for a quick test render")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--keep-open", action="store_true", help="don't quit the editor after rendering")
    ap.add_argument("--add-starter", action="store_true", help="unpack Starter Content (fire/smoke) into the project")
    ap.add_argument("--test-notiles", action="store_true",
                    help="pipeline test without Cesium ion token (flat ground), frames go to unreal_test/")
    a = ap.parse_args()
    project = Path(a.project)
    if a.add_starter:
        add_starter_content(project)
    res = check(project, need_token=False)
    if a.check or res is None:
        return
    exe, have = res
    enable_plugins(project, have)
    install_fluid_look(project, Path(exe))

    # absolute: Unreal runs from its own working directory, so a relative session path would not resolve there
    sess = Path(a.session).resolve() if a.session else sorted(p for p in (ROOT / "recordings").glob("2*") if (p / "fire.jsonl").exists())[-1]
    if not (sess / "unreal_mission.json").exists():
        from tools.export_unreal import main as export
        export(sess)
    token = json.loads((ROOT / "config.json").read_text()).get("cesium_ion_token", "")
    world = ""
    if not token and not a.test_notiles:
        wdir = sess / "unreal_world"
        if not (wdir / "terrain_near.glb").exists():
            from tools.export_unreal_world import main as export_world
            export_world(sess)
        world = wdir.as_posix()
    out = sess / ("unreal_test" if (a.test_notiles or a.range) else "unreal_render")
    out.mkdir(exist_ok=True)
    done = out / "_DONE.txt"
    if done.exists():
        done.unlink()
    register_startup_script(project, ROOT / "unreal" / "fire_recon_ue.py")
    env = dict(os.environ, CESIUM_ION_TOKEN=token,
               FIRESIM_UE_MISSION=(sess / "unreal_mission.json").as_posix(), FIRESIM_UE_OUT=out.as_posix(),
               FIRESIM_UE_RANGE=a.range, FIRESIM_UE_QUIT="0" if a.keep_open else "1",
               FIRESIM_UE_NOTILES="1" if (a.test_notiles or not token) else "0", FIRESIM_UE_WORLD=world)
    log = ROOT / "unreal" / "fire_recon_ue.log"
    if log.exists():
        log.unlink()
    print(f"[run] starting Unreal ... progress: {log}")
    subprocess.run([str(exe), str(project), "-log"], env=env)
    if not done.exists():
        print("[x] Unreal finished without a completed render - see", log)
        return
    if a.test_notiles or a.range:
        print(f"[run] test render finished: {out}")
        return
    print("[run] Unreal render complete, assembling the video ...")
    from tools.make_video import main as make_video
    make_video(sess)


if __name__ == "__main__":
    main()
