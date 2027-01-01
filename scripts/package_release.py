"""Generate release file history and package the Windows kit."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "release-history.json"


def digest(name: str, data: bytes) -> str:
    if not name.lower().endswith(".exe"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def load() -> dict:
    return json.loads(HISTORY.read_text(encoding="utf-8")) if HISTORY.exists() else {}


def add(history: dict, name: str, data: bytes) -> None:
    values = history.setdefault(name, [])
    h = digest(name, data)
    if h not in values:
        values.append(h)


def tracked() -> list[str]:
    return [f for f in git("ls-files", "-z").decode().split("\0") if f and f != "release-history.json"]


def generate() -> None:
    history = load()
    seen = set()
    for commit in git("rev-list", "--all").decode().splitlines():
        for line in git("ls-tree", "-r", "-z", commit).decode().split("\0"):
            if not line:
                continue
            meta, name = line.split("\t", 1)
            blob = meta.split()[2]
            if name == "release-history.json" or (name, blob) in seen:
                continue
            seen.add((name, blob))
            add(history, name, git("cat-file", "blob", blob))
    for name in tracked():
        add(history, name, (ROOT / name).read_bytes())
    HISTORY.write_text(json.dumps({k: sorted(v) for k, v in sorted(history.items())}, indent=2) + "\n", encoding="utf-8")


def package(exe: Path, output: Path) -> None:
    history = load()
    add(history, "FreestyleBot.exe", exe.read_bytes())
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
        for name in tracked():
            z.write(ROOT / name, "rl-freestyle-bot/" + name)
        z.write(exe, "rl-freestyle-bot/FreestyleBot.exe")
        z.writestr("rl-freestyle-bot/release-history.json",
                   json.dumps({k: sorted(v) for k, v in sorted(history.items())}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.exe and args.output:
        package(args.exe, args.output)
    else:
        generate()
