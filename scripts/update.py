"""Download and install the latest release while preserving local training data and settings."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import kit_runtime as rt

REPO = "fleu0411/rl-freestyle-bot"
PROTECTED = {
    ".venv", "venv", "checkpoints", "collision_meshes", "data", "logs", "tools",
    "wandb", ".git", "__pycache__",
}


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "rl-freestyle-bot-updater", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def download_latest(log=print, version: str | None = None) -> tuple[str, bytes]:
    if version:
        tag = version if version.startswith("v") else "v" + version
        api = f"https://api.github.com/repos/{REPO}/releases/tags/{tag}"
    else:
        api = f"https://api.github.com/repos/{REPO}/releases/latest"
    try:
        release = json.loads(fetch(api))
    except Exception as exc:
        # Unauthenticated GitHub API requests can hit rate limits; direct release URLs still work.
        log(f"Release lookup failed ({exc}); trying the direct download link.")
        if version:
            url = f"https://github.com/{REPO}/releases/download/{tag}/rl-freestyle-bot-{tag}.zip"
            return tag, fetch(url)
        req = urllib.request.Request(f"https://github.com/{REPO}/releases/latest", headers={"User-Agent": "rl-freestyle-bot-updater"})
        with urllib.request.urlopen(req, timeout=120) as r:
            final = r.geturl()
        tag = final.rstrip("/").split("/")[-1]
        if not re.fullmatch(r"v[0-9][A-Za-z0-9._-]*", tag):
            raise RuntimeError("Could not determine the latest release.") from exc
        return tag, fetch(f"https://github.com/{REPO}/releases/download/{tag}/rl-freestyle-bot-{tag}.zip")

    tag = release["tag_name"]
    assets = [a for a in release.get("assets", []) if a["name"].startswith("rl-freestyle-bot") and a["name"].endswith(".zip")]
    if not assets:
        raise RuntimeError(f"Release {tag} has no downloadable kit zip.")
    asset = assets[0]
    log(f"Downloading {tag}...")
    data = fetch(asset["browser_download_url"])
    digest = asset.get("digest") or ""
    if digest.startswith("sha256:") and hashlib.sha256(data).hexdigest() != digest.split(":", 1)[1]:
        raise RuntimeError("Downloaded update failed its checksum. Nothing was changed.")
    return tag, data


def extract(data: bytes, dest: Path) -> Path:
    import io
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            name = info.filename.replace("\\", "/")
            p = PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or (p.parts and ":" in p.parts[0]):
                raise RuntimeError(f"Unsafe path in update archive: {name}")
        z.extractall(dest)
    for candidate in [dest, *[p for p in dest.iterdir() if p.is_dir()]]:
        if (candidate / "train.py").is_file() and (candidate / "config.yaml").is_file() and (candidate / "kit_runtime.py").is_file():
            return candidate
    raise RuntimeError("The downloaded archive is not a valid RL Freestyle Bot kit.")


def _section_source(lines: list[str], key: str) -> tuple[int, int] | None:
    for i, line in enumerate(lines):
        if re.match(r"^" + re.escape(key) + r"\s*:", line):
            j = i + 1
            while j < len(lines):
                l = lines[j]
                if l.strip() and not l[0].isspace():
                    break
                j += 1
            return i, j
    return None


def merge_config(old_text: str, new_text: str) -> str:
    """Keep all user values and comments; add keys introduced by the new version."""
    import yaml
    old = yaml.safe_load(old_text) or {}
    new = yaml.safe_load(new_text) or {}
    if not isinstance(old, dict) or not isinstance(new, dict):
        raise RuntimeError("config.yaml must contain a YAML mapping. Nothing was changed.")

    merged = copy.deepcopy(old)
    # v1.0.0 paid 1.60 for the loose takeoff detector. Migrate only the unchanged default.
    migrate = not old.get("config_version") and old.get("rewards", {}).get("wall_takeoff") == 1.60
    if migrate:
        merged["rewards"]["wall_takeoff"] = new["rewards"]["wall_takeoff"]

    additions: dict[str, dict] = {}
    new_sections: dict = {}
    for key, value in new.items():
        if key == "config_version":
            continue
        if key not in merged:
            merged[key] = copy.deepcopy(value)
            new_sections[key] = value
        elif isinstance(value, dict) and isinstance(merged[key], dict):
            missing = {k: copy.deepcopy(v) for k, v in value.items() if k not in merged[key]}
            if missing:
                merged[key].update(missing)
                additions[key] = missing
    if "config_version" in new:
        merged["config_version"] = new["config_version"]

    lines = old_text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    if migrate:
        span = _section_source(lines, "rewards")
        if span:
            for i in range(span[0] + 1, span[1]):
                if re.match(r"^\s+wall_takeoff\s*:", lines[i]):
                    indent = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
                    lines[i] = f"{indent}wall_takeoff: {new['rewards']['wall_takeoff']}  # Base reward for a confirmed takeoff with the ball\n"
                    break

    for key, missing in additions.items():
        span = _section_source(lines, key)
        if not span:
            break
        start, end = span
        # Don't insert after trailing comments that introduce the following section.
        pos = end
        while pos > start + 1 and (not lines[pos - 1].strip() or lines[pos - 1].lstrip().startswith("#")):
            pos -= 1
        dumped = yaml.safe_dump(missing, sort_keys=False, allow_unicode=True, default_flow_style=False)
        lines[pos:pos] = ["  " + l + "\n" for l in dumped.splitlines()]

    for key, value in new_sections.items():
        if lines and lines[-1].strip():
            lines.append("\n")
        lines.append(yaml.safe_dump({key: value}, sort_keys=False, allow_unicode=True, default_flow_style=False))

    if "config_version" in new:
        span = _section_source(lines, "config_version")
        version_line = f'config_version: "{new["config_version"]}"\n'
        if span:
            lines[span[0]] = version_line
        else:
            lines.append(version_line)

    result = "".join(lines)
    try:
        if yaml.safe_load(result) == merged:
            return result
    except yaml.YAMLError:
        pass
    # Unusual YAML formatting (for example inline flow mappings): preserve values exactly.
    return yaml.safe_dump(merged, sort_keys=False, allow_unicode=True, default_flow_style=False)


def _parse_version(value):
    if value is None:
        return None
    m = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", str(value).strip())
    return tuple(int(x) for x in m.groups()) if m else None


def _versions(root: Path) -> list[tuple[int, int, int]]:
    found = []
    for name in ("VERSION", "kit_runtime.py"):
        try:
            text = (root / name).read_text(encoding="utf-8-sig")
        except OSError:
            continue
        if name == "kit_runtime.py":
            m = re.search(r"""(?m)^VERSION\s*=\s*['"]([^'"]+)['"]""", text)
            text = m.group(1) if m else ""
        v = _parse_version(text)
        if v:
            found.append(v)
    return found


def _fmt(v) -> str:
    return "v" + ".".join(str(x) for x in v)


def _normalized(name: str, data: bytes) -> bytes:
    if PurePosixPath(name).suffix.lower() == ".exe":
        return data
    return data.replace(b"\r\n", b"\n")


def _same(name: str, a: Path, b: Path) -> bool:
    return a.is_file() and b.is_file() and _normalized(name, a.read_bytes()) == _normalized(name, b.read_bytes())


def _digest(name: str, data: bytes) -> str:
    return hashlib.sha256(_normalized(name, data)).hexdigest()


def _is_downgrade(root: Path, source: Path, tag: str, log=print) -> bool:
    installed = _versions(root)
    incoming = _versions(source)
    tagged = _parse_version(tag)
    if tagged:
        incoming.append(tagged)
    if installed and not incoming:
        raise RuntimeError("Could not determine the downloaded version. The installed kit was not changed.")
    if installed and min(incoming) < max(installed):
        log(f"Installed kit is {_fmt(max(installed))}, which is newer than the update ({_fmt(min(incoming))}). "
            "Skipping the update; nothing was changed and training was left running.")
        return True
    return False


def _history(source: Path, root: Path) -> dict | None:
    history = {}
    found = False
    for base in (root, source):
        path = base / "release-history.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                raise RuntimeError("The release history is invalid. Nothing was changed.")
            found = True
            for name, hashes in data.items():
                history.setdefault(name, set()).update(hashes)
    return history if found else None


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".update-tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def install(root: Path, source: Path, tag: str, log=print, stop: bool = True) -> bool:
    """Install extracted files. Returns True if dependency requirements changed."""
    root = root.resolve()
    if _is_downgrade(root, source, tag, log=log):
        return False
    old_cfg = root / "config.yaml"
    new_cfg_text = (source / "config.yaml").read_text(encoding="utf-8-sig")
    merged = merge_config(old_cfg.read_text(encoding="utf-8-sig"), new_cfg_text) if old_cfg.exists() else new_cfg_text

    protected = set(PROTECTED)
    for k, p in rt.simple_paths(root).items():
        if k != "port":
            try:
                protected.add(p.resolve().relative_to(root).parts[0])
            except (ValueError, IndexError):
                pass

    history = _history(source, root)
    files: list[tuple[Path, str]] = []
    preserved: list[str] = []
    for src in sorted(source.rglob("*"), key=lambda p: (p == source / "VERSION", str(p))):
        if not src.is_file():
            continue
        rel = src.relative_to(source)
        if rel.parts[0] in protected or rel.as_posix() == "config.yaml":
            continue
        name = rel.as_posix()
        dst = root / rel
        if _same(name, src, dst):
            continue
        if history is not None and dst.exists() and name not in ("VERSION", "release-history.json"):
            if _digest(name, dst.read_bytes()) not in history.get(name, set()):
                preserved.append(name)
                continue
        files.append((src, name))

    for name in preserved:
        log(f"Keeping locally modified file: {name}")

    req = root / "requirements.txt"
    pending = rt.simple_paths(root)["data_dir"] / "update_pending_deps"
    incoming_req = req if "requirements.txt" in preserved else source / "requirements.txt"
    changed_deps = pending.exists() or not req.exists() or req.read_bytes().replace(b"\r\n", b"\n") != incoming_req.read_bytes().replace(b"\r\n", b"\n")
    cfg_changed = not old_cfg.exists() or old_cfg.read_text(encoding="utf-8-sig") != merged

    if not files and not cfg_changed:
        log(f"Already up to date with {tag}. No files were changed and training was left running.")
        return pending.exists()

    if stop:
        rt.stop_training(root, log=log)

    backup = rt.simple_paths(root)["data_dir"] / "update_backups" / time.strftime("%Y%m%d-%H%M%S")
    backup.mkdir(parents=True, exist_ok=True)

    if old_cfg.exists():
        shutil.copy2(old_cfg, backup / "config.yaml")

    applied: list[tuple[Path, Path | None]] = []
    try:
        for src, rel in files:
            if rel == "config.yaml":
                continue
            dst = root / rel
            saved = None
            if dst.exists():
                saved = backup / rel
                saved.parent.mkdir(parents=True, exist_ok=True)
                if rel == "FreestyleBot.exe":
                    # Windows allows a running executable to be renamed, but not overwritten.
                    if saved.exists():
                        saved.unlink()
                    shutil.copy2(dst, saved)
                    parked = backup / "running-FreestyleBot.exe"
                    os.replace(dst, parked)
                else:
                    shutil.copy2(dst, saved)
            applied.append((dst, saved))
            _atomic_copy(src, dst)

        if cfg_changed:
            saved_cfg = backup / "config.yaml" if old_cfg.exists() else None
            applied.append((old_cfg, saved_cfg))
            tmp = root / "config.yaml.update-tmp"
            tmp.write_text(merged, encoding="utf-8")
            os.replace(tmp, old_cfg)
    except Exception:
        log("Update failed while copying files; restoring the previous version.")
        for dst, saved in reversed(applied):
            try:
                if saved is not None and saved.exists():
                    if dst.exists() and dst.name == "FreestyleBot.exe":
                        dst.unlink()
                    _atomic_copy(saved, dst)
                elif dst.exists():
                    dst.unlink()
            except OSError as rollback_error:
                log(f"Could not restore {dst}: {rollback_error}")
        raise

    for name in preserved:
        try:
            _atomic_copy(source / name, rt.simple_paths(root)["data_dir"] / "update_conflicts" / name)
        except OSError as exc:
            log(f"Could not save the release copy of {name}: {exc}")
    if preserved:
        log("Release copies of locally modified files were saved in the update_conflicts folder inside the data folder.")

    if changed_deps:
        pending.parent.mkdir(parents=True, exist_ok=True)
        pending.write_text(tag, encoding="utf-8")
    log(f"Installed {tag}. Previous code and config backup: {backup}")
    return changed_deps


def install_dependencies(root: Path, changed: bool, log=print) -> None:
    pending = rt.simple_paths(root)["data_dir"] / "update_pending_deps"
    if not changed and not pending.exists():
        log("Dependencies unchanged; keeping the existing environment.")
        return
    py = rt.venv_python(root)
    if not py.exists():
        log("Python environment is not installed yet. Run Setup in the app.")
        return
    log("Dependencies changed; installing them...")
    e = rt.env(root)
    extra = [str(Path.home() / ".local" / "bin"), str(Path.home() / ".cargo" / "bin")]
    e["PATH"] = os.pathsep.join([e.get("PATH", ""), *extra])
    uv = shutil.which("uv", path=e["PATH"])
    if uv:
        cmd = [uv, "pip", "install", "--python", str(py), "-r", str(root / "requirements.txt")]
    else:
        cmd = [str(py), "-m", "pip", "install", "-r", str(root / "requirements.txt")]
    subprocess.run(cmd, cwd=str(root), env=e, check=True, stdin=subprocess.DEVNULL,
                   creationflags=rt.NO_WINDOW)
    pending.unlink(missing_ok=True)


def update(root: Path, log=print, version: str | None = None, archive: Path | None = None) -> str:
    root = root.resolve()
    if archive:
        tag, data = version or "local archive", archive.read_bytes()
    else:
        tag, data = download_latest(log, version)
    with tempfile.TemporaryDirectory(prefix="rl-freestyle-update-") as td:
        source = extract(data, Path(td))
        changed = install(root, source, tag, log=log)
    install_dependencies(root, changed, log=log)
    return tag


def main() -> int:
    parser = argparse.ArgumentParser(description="Update RL Freestyle Bot without losing training progress.")
    parser.add_argument("--yes", "-y", "--silent", dest="yes", action="store_true", help="Do not ask any questions")
    parser.add_argument("--root", default=str(HERE))
    parser.add_argument("--version", default=None, help="Install a specific release, e.g. v1.0.1")
    parser.add_argument("--archive", type=Path, default=None, help="Install an already downloaded release zip")
    parser.add_argument("--resume", action="store_true", help="Resume training in the background after updating")
    parser.add_argument("--reopen", action="store_true", help="Reopen the app after updating")
    args = parser.parse_args()
    root = Path(args.root).resolve()

    if not args.yes:
        answer = input("Stop training and install the latest update? Checkpoints and config edits will be kept. [Y/n] ")
        if answer.strip().lower() not in ("", "y", "yes"):
            return 0
    try:
        tag = update(root, log=lambda m: print(m, flush=True), version=args.version, archive=args.archive)
        print(f"Update finished: {tag}", flush=True)
        resume = args.resume
        if resume and rt.kit_processes(root, include_eval=False):
            print("Training is already running; leaving it unchanged.", flush=True)
            resume = False
        if args.reopen:
            exe = root / "FreestyleBot.exe"
            pyw = root / ".venv" / "Scripts" / "pythonw.exe"
            if rt.WINDOWS and exe.exists():
                cmd = [str(exe)]
                if resume:
                    cmd.append("--resume")
            elif rt.WINDOWS and pyw.exists():
                cmd = [str(pyw), str(root / "launcher_gui.py")]
                if resume:
                    cmd.append("--resume")
            else:
                cmd = [sys.executable, str(root / "launcher_gui.py")]
            subprocess.Popen(cmd, cwd=str(root), env=rt.env(root))
        elif resume:
            if not rt.venv_python(root).exists():
                raise RuntimeError("Updated, but cannot resume because .venv is missing. Run Setup.")
            p = rt.start_hidden(root, rt.training_args(root, resume=True, dashboard=True), "training.log")
            time.sleep(3)
            if p.poll() is not None:
                raise RuntimeError(f"Updated, but training exited with code {p.returncode}. See data/logs/training.log.")
            print(f"Training resumed (PID {p.pid}).", flush=True)
        return 0
    except Exception as exc:
        print(f"UPDATE FAILED: {exc}", file=sys.stderr, flush=True)
        if args.reopen:
            try:
                pyw = root / ".venv" / "Scripts" / "pythonw.exe"
                if rt.WINDOWS:
                    import ctypes
                    if pyw.exists():
                        subprocess.Popen([str(pyw), str(root / "launcher_gui.py")], cwd=str(root), env=rt.env(root))
                    ctypes.windll.user32.MessageBoxW(None, f"Update failed: {exc}\n\nSee data/logs/update.log.", "Freestyle Bot", 0x10)
            except Exception:
                pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
