"""Print an evaluation results.json as a compact table: python tools/eval_table.py [results.json]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "evaluation" / "results.json"
if p.is_dir():
    p = p / "results.json"
d = json.loads(p.read_text())
cols = [("scenario", 12), ("area_true", 8), ("area_err_pct", 7), ("iou", 6), ("centroid_err_m", 6),
        ("ros_true", 6), ("ros_brain", 6), ("ros_err_pct", 7), ("dir_true", 5), ("dir_brain", 5), ("dir_err_deg", 5), ("dir_ok", 5),
        ("intensity_true", 6), ("intensity_brain", 6), ("laps", 4)]
print(" ".join(f"{c[:w]:>{w}}" for c, w in cols))
for r in d["scenarios"]:
    print(" ".join(f"{str(r.get(c, '')):>{w}}"[:max(w, len(str(r.get(c, ''))))] for c, w in cols))
s = d["summary"]
print(f"\narea |err| mean {s['area_err_pct']['mean_abs']:.1f}%  bias {s['area_bias_pct']:+.1f}%   IoU mean {s['iou']['mean']:.3f} min {s['iou']['min']:.3f}")
print(f"ROS  |err| mean {s['ros_err_pct']['mean_abs']:.1f}%  median {s['ros_err_pct']['median_abs']:.1f}%  bias {s['ros_bias_pct']:+.1f}%")
print(f"dir  |err| mean {s['dir_err_deg']['mean_abs']:.0f} deg  median {s['dir_err_deg']['median_abs']:.0f}  max {s['dir_err_deg']['max_abs']:.0f}")
print(f"head direction acceptable (true spread there >= 80 % of head ROS): {s.get('dir_ok_pct', 0):.0f}% of scenarios")
print(f"centroid err mean {s['centroid_err_m']['mean_abs']:.1f} m")
