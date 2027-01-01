"""Standard-library helpers shared by the app and the updater."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

VERSION = "1.0.2"
WINDOWS = os.name == "nt"
NO_WINDOW = 0x08000000 if WINDOWS else 0


def read_json(path: Path) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def simple_paths(root: Path) -> dict:
    """Read custom paths without requiring PyYAML (the app must open before setup)."""
    paths = {"checkpoints_dir": "checkpoints", "data_dir": "data", "collision_meshes": "collision_meshes"}
    port = 8765
    section = ""
    try:
        lines = (root / "config.yaml").read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        lines = []
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line[0].isspace():
            section = line.split(":", 1)[0].strip()
            continue
        if ":" not in line:
            continue
        k, v = line.strip().split(":", 1)
        v = v.split(" #", 1)[0].strip().strip("'\"")
        if section == "paths" and k in paths and v:
            paths[k] = v
        if section == "dashboard" and k == "port":
            try:
                port = int(v)
            except ValueError:
                pass
    result = {}
    for k, v in paths.items():
        p = Path(v.replace("\\", os.sep)) if not WINDOWS else Path(v)
        result[k] = p if p.is_absolute() else root / p
    result["port"] = port
    return result


def venv_python(root: Path) -> Path:
    return root / ".venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")


def env(root: Path) -> dict:
    e = os.environ.copy()
    e["PYTHONUNBUFFERED"] = "1"
    e["PYTHONIOENCODING"] = "utf-8"
    e["PYTHONPATH"] = str(root) + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    return e


def list_processes() -> list[dict]:
    if WINDOWS:
        cmd = (
            "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
            "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine "
            "| ConvertTo-Json -Compress"
        )
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", cmd],
            stderr=subprocess.DEVNULL, creationflags=NO_WINDOW, timeout=30,
        ).decode("utf-8-sig", errors="replace")
        data = json.loads(out or "[]")
        if isinstance(data, dict):
            data = [data]
        return [
            {"pid": int(p["ProcessId"]), "ppid": int(p.get("ParentProcessId") or 0),
             "exe": p.get("ExecutablePath") or "", "cmd": p.get("CommandLine") or "", "cwd": ""}
            for p in data
        ]
    result = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            status = (p / "status").read_text()
            ppid = int(next(l.split()[1] for l in status.splitlines() if l.startswith("PPid:")))
            args = (p / "cmdline").read_bytes().split(bytes([0]))
            cmd = " ".join(a.decode(errors="replace") for a in args if a)
            try:
                exe = os.readlink(p / "exe")
            except OSError:
                exe = ""
            try:
                cwd = os.readlink(p / "cwd")
            except OSError:
                cwd = ""
            # On Linux, /proc/exe resolves the venv symlink; command line retains the venv path.
            result.append({"pid": int(p.name), "ppid": ppid, "exe": exe, "cmd": cmd, "cwd": cwd})
        except (OSError, StopIteration, ValueError):
            continue
    return result


def _norm(s: str) -> str:
    s = s.replace("/", "\\") if WINDOWS else s
    return s.lower() if WINDOWS else s


def belongs_to(root: Path, p: dict) -> bool:
    r = _norm(str(root.resolve()))
    sep = "\\" if WINDOWS else "/"
    prefix = r + sep
    if p.get("exe") and _norm(p["exe"]).startswith(prefix):
        return True
    if p.get("cwd") and (_norm(p["cwd"]) == r or _norm(p["cwd"]).startswith(prefix)):
        return True
    c = _norm(p.get("cmd", ""))
    return prefix in c


def kit_processes(root: Path, include_eval: bool = True) -> list[dict]:
    """Find this kit's training/evaluation processes and all their child workers."""
    procs = list_processes()
    roots = []
    names = ["train.py", "eval_league.py"] if include_eval else ["train.py"]
    recorded = read_json(simple_paths(root)["data_dir"] / "training_process.json")
    for p in procs:
        if p["pid"] == os.getpid():
            continue
        c = p["cmd"].replace("\\", "/")
        tokens = c.replace('"', " ").replace("'", " ").split()
        is_target = any(t.split("/")[-1].lower() in names for t in tokens[1:])
        if not is_target:
            continue
        if belongs_to(root, p):
            roots.append(p)
        elif recorded.get("pid") == p["pid"] and recorded.get("root") == str(root.resolve()):
            # Only trust the recorded PID if the process was recorded by this kit.
            if recorded.get("create_time") is None or _same_creation(p["pid"], recorded["create_time"]):
                roots.append(p)

    found = {p["pid"]: p for p in roots}
    changed = True
    while changed:
        changed = False
        for p in procs:
            if p["pid"] not in found and p["ppid"] in found and p["pid"] != os.getpid():
                found[p["pid"]] = p
                changed = True
    return list(found.values())


def _same_creation(pid: int, expected: float) -> bool:
    try:
        import psutil
        return abs(psutil.Process(pid).create_time() - float(expected)) < 1.0
    except Exception:
        return False


def alive(pid: int) -> bool:
    if WINDOWS:
        import ctypes
        from ctypes import wintypes
        k = ctypes.windll.kernel32
        k.OpenProcess.restype = wintypes.HANDLE
        h = k.OpenProcess(0x1000, False, int(pid))
        if not h:
            return False
        try:
            code = wintypes.DWORD()
            if not k.GetExitCodeProcess(wintypes.HANDLE(h), ctypes.byref(code)):
                return False
            return code.value == 259
        finally:
            k.CloseHandle(wintypes.HANDLE(h))
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        if stat.split(")")[-1].split()[0] == "Z":
            return False
        return True
    except OSError:
        return False


def kill_tree(pid: int) -> None:
    if WINDOWS:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def stop_training(root: Path, log=print, timeout: float = 45.0) -> None:
    procs = kit_processes(root)
    if not procs:
        log("No training process is running for this kit.")
        return
    paths = simple_paths(root)
    data = paths["data_dir"]
    recorded = read_json(data / "training_process.json")
    ids = {p["pid"] for p in procs}
    stop_file = data / "stop.request"

    if recorded.get("pid") in ids and recorded.get("graceful_stop"):
        data.mkdir(parents=True, exist_ok=True)
        stop_file.write_text("stop", encoding="utf-8")
        log("Stopping training and saving a checkpoint...")
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not any(alive(p["pid"]) for p in procs):
                break
            time.sleep(0.5)
    else:
        log("Stopping the older training process; its latest saved checkpoint will be kept.")

    for p in reversed(procs):
        if alive(p["pid"]):
            kill_tree(p["pid"])
    deadline = time.time() + 10
    while time.time() < deadline and any(alive(p["pid"]) for p in procs):
        time.sleep(0.2)
    if not WINDOWS:
        for p in procs:
            if alive(p["pid"]):
                try:
                    os.kill(p["pid"], signal.SIGKILL)
                except ProcessLookupError:
                    pass
    if any(alive(p["pid"]) for p in procs):
        raise RuntimeError("Could not stop all training processes. Close them and try again.")
    try:
        stop_file.unlink()
    except FileNotFoundError:
        pass
    stats_path = data / "training_stats.json"
    stats = read_json(stats_path)
    if stats:
        stats["status"] = "stopped"
        stats["sps"] = 0
        stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    log("Training stopped.")


def start_hidden(root: Path, args: list[str], log_name: str) -> subprocess.Popen:
    logs = root / "data" / "logs"
    # Resolve custom data directory.
    logs = simple_paths(root)["data_dir"] / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    f = open(logs / log_name, "a", encoding="utf-8", errors="replace")
    kwargs = {}
    if WINDOWS:
        kwargs["creationflags"] = NO_WINDOW | 0x00000200  # hidden, independent process group
    else:
        kwargs["start_new_session"] = True
    try:
        return subprocess.Popen(args, cwd=str(root), stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                env=env(root), **kwargs)
    finally:
        f.close()


def training_args(root: Path, resume: bool = True, dashboard: bool = True) -> list[str]:
    args = [str(venv_python(root)), "-u", str(root / "train.py"), "--resume" if resume else "--fresh"]
    if dashboard:
        args.append("--open-dashboard")
    return args
