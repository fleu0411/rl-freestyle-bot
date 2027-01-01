"""
Automates dumping RocketSim collision meshes from the user's own Rocket League install
using ZealanL's official RLArenaCollisionDumper.exe (no Rocket League files are ever bundled).
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import List, Optional

DUMPER_URL = "https://github.com/ZealanL/RLArenaCollisionDumper/releases/download/v1.0.0/RLArenaCollisionDumper.exe"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = PROJECT_ROOT / "tools"
MESH_DEST = PROJECT_ROOT / "collision_meshes"

COMMON_RL_PATHS = [
    # Epic Games default locations
    Path(r"C:\Program Files\Epic Games\rocketleague\TAGame\CookedPCConsole"),
    Path(r"D:\Epic Games\rocketleague\TAGame\CookedPCConsole"),
    Path(r"E:\Epic Games\rocketleague\TAGame\CookedPCConsole"),
    # Steam default locations
    Path(r"C:\Program Files (x86)\Steam\steamapps\common\rocketleague\TAGame\CookedPCConsole"),
    Path(r"D:\SteamLibrary\steamapps\common\rocketleague\TAGame\CookedPCConsole"),
    Path(r"E:\SteamLibrary\steamapps\common\rocketleague\TAGame\CookedPCConsole"),
]


def has_meshes(folder: Path) -> bool:
    return folder.exists() and any(folder.rglob("*.cmf"))


def find_cooked_pc_console(custom_path: Optional[str] = None) -> Optional[Path]:
    candidates: List[Path] = []
    if custom_path:
        p = Path(custom_path)
        candidates.append(p)
        candidates.append(p / "TAGame" / "CookedPCConsole")
    candidates.extend(COMMON_RL_PATHS)
    for c in candidates:
        if c.exists() and c.is_dir():
            return c
    return None


def download_dumper() -> Path:
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    exe_path = TOOLS_DIR / "RLArenaCollisionDumper.exe"
    if exe_path.exists() and exe_path.stat().st_size > 10_000:
        print(f"Using cached {exe_path}")
        return exe_path
    print(f"Downloading RLArenaCollisionDumper.exe from {DUMPER_URL} ...")
    urllib.request.urlretrieve(DUMPER_URL, exe_path)
    print(f"Downloaded to {exe_path}")
    return exe_path


def is_rocket_league_running() -> bool:
    if platform.system() != "Windows":
        return False
    try:
        res = subprocess.run(["tasklist", "/FI", "IMAGENAME eq RocketLeague.exe"], capture_output=True, text=True)
        return "RocketLeague.exe" in res.stdout
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump RocketSim collision meshes from your Rocket League install.")
    parser.add_argument("--rl-path", default=None, help="Path to Rocket League folder or TAGame\\CookedPCConsole")
    parser.add_argument("--silent", action="store_true", help="Non-interactive mode (do not prompt for input)")
    args = parser.parse_args()

    if has_meshes(MESH_DEST):
        print(f"Collision meshes already exist in {MESH_DEST} — skipping dump.")
        return

    if platform.system() != "Windows":
        print("RLArenaCollisionDumper.exe is a Windows tool.")
        print("Run this script on your Windows PC where Rocket League is installed.")
        sys.exit(1)

    if is_rocket_league_running():
        print("WARNING: RocketLeague.exe appears to be running. Please close Rocket League first, then re-run.")
        sys.exit(2)

    cooked = find_cooked_pc_console(args.rl_path)
    if cooked is None and not args.silent:
        print("Could not auto-detect Rocket League in standard Steam/Epic folders.")
        user_in = input("Paste your Rocket League install folder (or press Enter to cancel): ").strip().strip('"')
        if user_in:
            cooked = find_cooked_pc_console(user_in)

    if cooked is None:
        print("ERROR: Could not locate Rocket League's TAGame\\CookedPCConsole directory.")
        print('Pass it manually with: python scripts/dump_meshes.py --rl-path "C:\\Path\\To\\rocketleague"')
        sys.exit(1)

    print(f"Found Rocket League CookedPCConsole: {cooked}")
    exe_path = download_dumper()

    work_dir = TOOLS_DIR / "dump_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    print("Running RLArenaCollisionDumper.exe (this usually takes 10-30 seconds)...")
    res = subprocess.run([str(exe_path), str(cooked)], cwd=str(work_dir))
    dumped = work_dir / "collision_meshes"

    if res.returncode != 0 or not has_meshes(dumped):
        # Some versions accept interactive/default path without args
        res2 = subprocess.run([str(exe_path)], cwd=str(work_dir))
        if res2.returncode != 0 or not has_meshes(dumped):
            print("ERROR: RLArenaCollisionDumper did not produce collision_meshes/.")
            print(f"You can run {exe_path} manually and copy the generated collision_meshes folder to {MESH_DEST}")
            sys.exit(1)

    if MESH_DEST.exists():
        shutil.rmtree(MESH_DEST)
    shutil.copytree(dumped, MESH_DEST)
    shutil.rmtree(work_dir, ignore_errors=True)
    print(f"SUCCESS: Collision meshes dumped to {MESH_DEST}")


if __name__ == "__main__":
    main()
