"""Download the ArduCopter SITL build for Windows (the same one Mission Planner uses) into sitl/.

    python tools/get_sitl.py           # skips files that are already there
    python tools/get_sitl.py --force   # re-download everything

Source: https://firmware.ardupilot.org/Tools/MissionPlanner/sitl/CopterStable/
(ArduCopter.elf built with Cygwin, plus the Cygwin runtime DLLs it needs). On Linux/WSL build SITL from
the ArduPilot source instead (./waf configure --board sitl && ./waf copter) and copy bin/arducopter here
as ArduCopter.elf.
"""
import argparse
import sys
import urllib.request
from pathlib import Path

BASE = "https://firmware.ardupilot.org/Tools/MissionPlanner/sitl/CopterStable/"
FILES = ["ArduCopter.elf", "cygatomic-1.dll", "cyggcc_s-1.dll", "cyggcc_s-seh-1.dll", "cyggomp-1.dll",
         "cygiconv-2.dll", "cygintl-8.dll", "cygquadmath-0.dll", "cygssp-0.dll", "cygstdc++-6.dll",
         "cygwin1.dll", "git.txt"]
SITL = Path(__file__).resolve().parents[1] / "sitl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    a = ap.parse_args()
    SITL.mkdir(exist_ok=True)
    for name in FILES:
        dst = SITL / name
        if dst.exists() and dst.stat().st_size > 0 and not a.force:
            print(f"[ok]   {name} (already there)")
            continue
        print(f"[get]  {name} ...", end="", flush=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        try:
            with urllib.request.urlopen(BASE + name, timeout=60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 16):
                    f.write(chunk)
        except Exception as e:
            tmp.unlink(missing_ok=True)
            print(f" failed: {e}")
            sys.exit(1)
        tmp.replace(dst)
        print(f" {dst.stat().st_size / 1e6:.1f} MB")
    print("[done] SITL ready in", SITL)


if __name__ == "__main__":
    main()
