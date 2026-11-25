import os, sys, unreal
sys.path.insert(0, r"C:\Users\ahmed\Desktop\Simulation\unreal")
import fire_recon_ue as fr
for p in ("/Game/FireRecon/FX/M_FlameCard", "/Game/FireRecon/FX/MI_Flame_10000", "/Game/FireRecon/FX/MI_Flame_6000", "/Game/FireRecon/FX/MI_Flame_15000", "/Game/FireRecon/FX/MI_Flame_40000", "/Game/FireRecon/FX/MI_Flame_30000",
          "/Game/FireRecon/FX/MI_Flame_90000", "/Game/FireRecon/FX/MI_Flame_800", "/Game/FireRecon/FX/MI_Flame_2500", "/Game/FireRecon/FX/MI_Flame_8000", "/Game/FireRecon/FX/MI_Flame_Mission"):
    if unreal.EditorAssetLibrary.does_asset_exist(p):
        unreal.EditorAssetLibrary.delete_asset(p)
m = fr.flame_material()
for g in (6000, 15000, 40000):
    fr.flame_instance(m, f"MI_Flame_{g}", float(g))
fr.flame_instance(m, "MI_Flame_Mission", fr.FLAME_GLOW)
print("FLAMECHECK done")
