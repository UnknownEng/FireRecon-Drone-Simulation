"""Create the wildfire look for the NiagaraFluids gas sims (run headless by tools/unreal_render.py).

The fluid emitters drive their volume material (MI_3DGas_Base) from inside the Niagara system, so the look can't
be changed per component. Instead this makes /Game/FireRecon/FX/MI_3DGas_Base, a material instance whose parent is
a copy of the fluid volume material with its outputs scaled (brighter flames that read in full sunlight, darker
brown-grey smoke), and tools/unreal_render.py adds a CoreRedirect in DefaultEngine.ini so the templates load it
instead of the plugin's own MI_3DGas_Base.

Env: FIRESIM_FLUID_GAIN (flame emissive multiplier), FIRESIM_FLUID_ALBEDO "r,g,b", FIRESIM_FLUID_EXTINCTION.
"""
import os
import sys

import unreal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fire_recon_ue as fr  # noqa: E402  (does nothing at import without FIRESIM_UE_MISSION)

gain = float(os.environ.get("FIRESIM_FLUID_GAIN", "60"))
albedo = tuple(float(x) for x in os.environ.get("FIRESIM_FLUID_ALBEDO", "0.42,0.38,0.34").split(","))
ext = float(os.environ.get("FIRESIM_FLUID_EXTINCTION", "1.5"))
name = f"M_FluidFire_g{gain:g}_a{int(albedo[0] * 100)}_e{ext:g}".replace(".", "p")

unreal.AssetRegistryHelpers.get_asset_registry().scan_paths_synchronous(["/NiagaraFluids"], True)
mat = fr.fluid_material(name, gain, albedo, ext)
mi_path = fr.ROOT_PKG + "/FX/MI_3DGas_Base"
if unreal.EditorAssetLibrary.does_asset_exist(mi_path):
    mi = unreal.EditorAssetLibrary.load_asset(mi_path)
else:
    mi = unreal.AssetToolsHelpers.get_asset_tools().create_asset("MI_3DGas_Base", fr.ROOT_PKG + "/FX",
                                                                 unreal.MaterialInstanceConstant,
                                                                 unreal.MaterialInstanceConstantFactoryNew())
unreal.MaterialEditingLibrary.set_material_instance_parent(mi, mat)
unreal.MaterialEditingLibrary.update_material_instance(mi)
unreal.EditorAssetLibrary.save_asset(mi_path)
fr.log(f"fluid look: {mi_path} -> {name}")
print(f"FLUID_LOOK_OK {name}")
