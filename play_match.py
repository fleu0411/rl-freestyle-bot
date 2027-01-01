"""Start an offline 1v1 RLBot v5 match against the latest FreestyleRL checkpoint."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import psutil

import kit_runtime

SERVER_URL = "https://github.com/RLBot/core/releases/download/v5.0.1/RLBotServer.exe"
SERVER_SHA256 = "ead8a7d0517ae79998dee6490c5955d3634cbc7d9281adaa5a1fb1e01e11a4d8"
CONFIG = ROOT / "match.toml"


def log(message: str) -> None:
    print(f"[Play] {time.strftime('%H:%M:%S')} {message}", flush=True)


def named_processes(name: str) -> list[psutil.Process]:
    found = []
    for p in psutil.process_iter(["name"]):
        if (p.info.get("name") or "").lower() == name.lower() + ".exe":
            found.append(p)
    return found


def steam_executable() -> Path:
    import winreg

    for hive, key, value in [
        (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamExe"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam", "InstallPath"),
    ]:
        try:
            with winreg.OpenKey(hive, key) as k:
                p = Path(winreg.QueryValueEx(k, value)[0])
            if value == "InstallPath":
                p = p / "steam.exe"
            if p.is_file():
                return p
        except OSError:
            pass
    for base in [os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), os.environ.get("ProgramFiles", r"C:\Program Files")]:
        p = Path(base) / "Steam" / "steam.exe"
        if p.is_file():
            return p
    raise RuntimeError("Steam was not found. Install Steam and sign in, then try again.")


def steam_signed_in() -> bool:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam\ActiveProcess") as k:
            return bool(winreg.QueryValueEx(k, "ActiveUser")[0])
    except OSError:
        return False


def ensure_steam() -> None:
    if named_processes("steam") and steam_signed_in():
        log("Steam is running and signed in.")
        return
    if not named_processes("steam"):
        steam = steam_executable()
        log("Starting Steam...")
        subprocess.Popen([str(steam)], cwd=str(steam.parent))
    log("Waiting for Steam sign-in. Sign in to Steam if it asks you to.")
    deadline = time.time() + 180
    while time.time() < deadline:
        if named_processes("steam") and steam_signed_in():
            time.sleep(2)
            return
        time.sleep(1)
    raise RuntimeError("Steam did not finish signing in. Open Steam, sign in, and double-click Play vs Bot.bat again.")


def server_executable() -> Path:
    path = Path(os.environ["LOCALAPPDATA"]) / "RLBot5" / "bin" / "RLBotServer.exe"
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    log("Downloading RLBot v5 from the official RLBot GitHub release...")
    req = urllib.request.Request(SERVER_URL, headers={"User-Agent": "rl-freestyle-bot"})
    with urllib.request.urlopen(req, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SERVER_SHA256:
        raise RuntimeError("The downloaded RLBot server failed its checksum verification.")
    tmp = path.with_suffix(".exe.download")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def lower_training_priority(saved: dict) -> None:
    """Lower only this kit's training processes. Training keeps running."""
    for info in kit_runtime.kit_processes(ROOT):
        try:
            p = psutil.Process(info["pid"])
            current = p.nice()
            if current in (psutil.ABOVE_NORMAL_PRIORITY_CLASS, psutil.HIGH_PRIORITY_CLASS, psutil.REALTIME_PRIORITY_CLASS):
                key = (p.pid, p.create_time())
                p.nice(psutil.NORMAL_PRIORITY_CLASS)
                saved.setdefault(key, current)
        except psutil.Error:
            pass


def restore_training_priority(saved: dict) -> None:
    for (pid, created), priority in saved.items():
        try:
            p = psutil.Process(pid)
            if p.create_time() == created and p.nice() == psutil.NORMAL_PRIORITY_CLASS:
                p.nice(priority)
        except psutil.Error:
            pass


def show_game_window(focused: bool) -> bool:
    """Make Rocket League visible; bring it forward once when the match is ready."""
    from ctypes import wintypes

    pids = {p.pid for p in named_processes("RocketLeague")}
    if not pids:
        return focused
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    handles = []
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def callback(hwnd, _):
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value in pids:
            title = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, title, 256)
            if title.value == "Rocket League" or title.value.startswith("Rocket League ("):
                handles.append(hwnd)
        return True

    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.EnumWindows(callback_type(callback), 0)
    for hwnd in handles:
        if not focused or not user32.IsWindowVisible(hwnd):
            user32.ShowWindow(hwnd, 5)
            user32.SetForegroundWindow(hwnd)
        return True
    return focused


def other_launcher_running() -> bool:
    me = psutil.Process()
    relatives = {me.pid}
    relatives.update(p.pid for p in me.parents())
    relatives.update(p.pid for p in me.children(recursive=True))
    target = os.path.normcase(str(ROOT / "play_match.py"))
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            if p.pid in relatives:
                continue
            for arg in (p.info.get("cmdline") or [])[1:]:
                if os.path.normcase(arg) == target:
                    return True
        except psutil.Error:
            pass
    return False


class Tee:
    def __init__(self, stream, file):
        self.stream = stream
        self.file = file

    def write(self, text):
        for out in (self.stream, self.file):
            if out is not None:
                try:
                    out.write(text)
                    out.flush()
                except (OSError, ValueError):
                    pass
        return len(text)

    def flush(self):
        for out in (self.stream, self.file):
            if out is not None:
                try:
                    out.flush()
                except (OSError, ValueError):
                    pass

    def isatty(self):
        return False


def run(logs: Path, saved: dict) -> int:
    from rlbot import flat
    from rlbot.config import load_match_config
    from rlbot.managers import MatchManager
    from rlbot.utils import gateway

    config = load_match_config(CONFIG)
    if other_launcher_running():
        log("A match launcher is already open. Switch to Rocket League to play.")
        show_game_window(False)
        return 0

    games = named_processes("RocketLeague")
    servers = named_processes("RLBotServer")
    if games:
        game = games[0]
        args = game.cmdline()
        if not any("-rlbot" in a.lower() for a in args):
            raise RuntimeError("Rocket League is already open outside RLBot. Close Rocket League, then double-click Play vs Bot.bat again.")
        if "steamapps" not in game.exe().replace("/", "\\").lower().split("\\"):
            raise RuntimeError("A non-Steam copy of Rocket League is open. Close it, then double-click Play vs Bot.bat again.")

    lower_training_priority(saved)
    ensure_steam()
    exe = server_executable()

    # Reuse a running server only if it is already attached to an RLBot game.
    if games and not servers:
        raise RuntimeError("Rocket League is open without its RLBot server. Close Rocket League, then double-click Play vs Bot.bat again.")

    if servers:
        manager = MatchManager(exe)
    else:
        port = gateway.find_open_server_port()
        game_port = 23233
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", game_port))
            except OSError:
                s.close()
                with socket.socket() as t:
                    t.bind(("127.0.0.1", 0))
                    game_port = t.getsockname()[1]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        with open(logs / "rlbot_server.log", "a", encoding="utf-8", errors="replace") as out:
            out.write(f"\n--- RLBot server started {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
            out.flush()
            proc = subprocess.Popen(
                [str(exe), str(port), str(game_port)],
                cwd=str(exe.parent),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                env=env,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        log(f"RLBot server started (PID {proc.pid}).")
        time.sleep(0.5)
        if proc.poll() is not None:
            raise RuntimeError("RLBot server exited during startup. See data/logs/rlbot_server.log.")
        manager = MatchManager(exe)
        deadline = time.time() + 15
        while not named_processes("RLBotServer") and time.time() < deadline:
            time.sleep(0.2)

    log("Starting an offline 1v1 on DFH Stadium through Steam. You are Blue; FreestyleRL is Orange.")
    manager.start_match(config, wait_for_start=False)
    started = time.time()
    ready = False
    focused = False
    seen_game = False
    missing_since = None
    last_status = 0.0

    try:
        while True:
            time.sleep(1)
            now = time.time()
            games = named_processes("RocketLeague")
            if games:
                seen_game = True
                missing_since = None
            elif seen_game:
                if missing_since is None:
                    missing_since = now
                elif now - missing_since > 5:
                    log("Rocket League closed.")
                    return 0
            elif now - started > 120:
                raise RuntimeError("Rocket League did not start. See data/logs/rlbot_server.log.")

            if not named_processes("RLBotServer"):
                if seen_game and not games:
                    return 0
                raise RuntimeError("RLBot server stopped. See data/logs/rlbot_server.log.")

            packet = manager.packet
            if packet is not None and packet.players and packet.match_info.match_phase not in (
                flat.MatchPhase.Inactive, flat.MatchPhase.Ended
            ):
                if not ready:
                    ready = True
                    log("Match is ready. You are Blue; FreestyleRL is Orange. Enjoy the game!")
                if not focused:
                    focused = show_game_window(False)

            if now - last_status >= 15:
                last_status = now
                lower_training_priority(saved)
                if packet is not None:
                    info = packet.match_info
                    # Avoid recording the user's Steam display name in the status log.
                    bots = [p for p in packet.players if p.name == "FreestyleRL"]
                    details = ""
                    for p in bots:
                        v = p.physics.velocity
                        loc = p.physics.location
                        c = p.last_input
                        details = (
                            f" FreestyleRL position=({loc.x:.0f}, {loc.y:.0f}, {loc.z:.0f})"
                            f" speed={(v.x*v.x+v.y*v.y+v.z*v.z)**0.5:.0f}"
                            f" throttle={c.throttle:.2f} boost={c.boost}"
                        )
                    log(f"Phase={info.match_phase}, frame={info.frame_num}, players={len(packet.players)}.{details}")
                else:
                    log("Waiting for Rocket League to load...")
    finally:
        try:
            manager.disconnect()
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate the match configuration without starting a match.")
    args = parser.parse_args()

    if args.check:
        from rlbot.config import load_match_config
        c = load_match_config(CONFIG)
        print(f"Launcher: {c.launcher}; mode: {c.game_mode}; map: {c.game_map_upk}; players: {len(c.player_configurations)}")
        return 0
    if os.name != "nt":
        print("Play vs Bot is for Windows.")
        return 1

    os.chdir(ROOT)
    logs = kit_runtime.simple_paths(ROOT)["data_dir"] / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / "play_match.log", "a", encoding="utf-8", errors="replace") as f:
        stdout, stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(stdout, f), Tee(stderr, f)
        saved: dict = {}
        try:
            return run(logs, saved)
        except KeyboardInterrupt:
            log("Stopped monitoring. Quit Rocket League to end the match.")
            return 0
        except Exception as exc:
            import traceback
            traceback.print_exc(file=f)
            log(f"Error: {exc}")
            return 1
        finally:
            restore_training_priority(saved)
            sys.stdout, sys.stderr = stdout, stderr


if __name__ == "__main__":
    raise SystemExit(main())
