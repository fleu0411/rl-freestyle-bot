"""Desktop app for the RL Freestyle Bot Training Kit."""
from __future__ import annotations

import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

FROZEN = bool(getattr(sys, "frozen", False))
PROJECT_ROOT = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import kit_runtime as rt

BG = "#0b0f17"
CARD = "#131a26"
TEXT = "#e6edf7"
MUTED = "#8ea1bd"


def _python_exe() -> str:
    p = rt.venv_python(PROJECT_ROOT)
    if p.exists():
        return str(p)
    if FROZEN:
        return "python"
    return sys.executable


def open_path(path: Path) -> None:
    if rt.WINDOWS:
        os.startfile(str(path))
    else:
        subprocess.Popen(["xdg-open", str(path)])


def setup_command(silent: bool = True) -> list[str]:
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(PROJECT_ROOT / "setup.ps1")]
    if silent:
        cmd.append("-Silent")
    return cmd


class Controller:
    """Actions shared by the desktop window and the console fallback."""

    def __init__(self) -> None:
        self.root = PROJECT_ROOT
        self.process = None
        self.kind = ""
        self.external_pids: list[int] = []
        self.dashboard = None

    @property
    def paths(self):
        return rt.simple_paths(self.root)

    def latest_checkpoint(self):
        found = []
        ck = self.paths["checkpoints_dir"]
        if ck.exists():
            for policy in ck.rglob("PPO_POLICY.pt"):
                bk = rt.read_json(policy.parent / "BOOK_KEEPING_VARS.json")
                ts = int(bk.get("cumulative_timesteps", 0) or (int(policy.parent.name) if policy.parent.name.isdigit() else 0))
                found.append((ts, policy.parent))
        return max(found, key=lambda x: x[0]) if found else None

    def detect_existing(self) -> None:
        try:
            procs = rt.kit_processes(self.root)
            self.external_pids = [p["pid"] for p in procs]
        except Exception:
            self.external_pids = []

    def running(self) -> bool:
        if self.process is not None and self.process.poll() is None:
            return True
        self.external_pids = [p for p in self.external_pids if rt.alive(p)]
        return bool(self.external_pids)

    def ensure_idle(self) -> None:
        if self.running():
            raise RuntimeError("Another task is already running. Stop it or wait for it to finish first.")

    def launch(self, kind: str, args: list[str], log_name: str):
        self.ensure_idle()
        self.process = rt.start_hidden(self.root, args, log_name)
        self.kind = kind
        return self.process

    def setup(self):
        if not rt.WINDOWS:
            raise RuntimeError("Setup must be run on the Windows PC where Rocket League is installed.")
        return self.launch("setup", setup_command(True), "setup.log")

    def train(self, resume: bool):
        self.ensure_idle()
        if not rt.venv_python(self.root).exists():
            raise RuntimeError("Click Setup first to install everything the kit needs.")
        self.detect_existing()
        self.ensure_idle()
        path = self.paths["data_dir"] / "stop.request"
        if path.exists():
            path.unlink()
        p = self.launch("training", rt.training_args(self.root, resume=resume, dashboard=False), "training.log")
        self.open_dashboard()
        return p

    def url(self) -> str:
        return f"http://127.0.0.1:{self.paths['port']}"

    def dashboard_alive(self) -> bool:
        try:
            with urllib.request.urlopen(self.url() + "/api/stats", timeout=0.4) as r:
                return r.status == 200
        except Exception:
            return False

    def serve_dashboard(self) -> bool:
        if self.dashboard_alive():
            return True
        try:
            from src.dashboard import start_dashboard_server
            data = self.paths["data_dir"]
            data.mkdir(parents=True, exist_ok=True)
            self.dashboard = start_dashboard_server(data, host="127.0.0.1", port=int(self.paths["port"]))
            return self.dashboard is not None
        except Exception:
            # Retry briefly: training may be starting its server at the same moment.
            time.sleep(0.3)
            return self.dashboard_alive()

    def open_dashboard(self) -> None:
        if self.serve_dashboard():
            webbrowser.open(self.url())
            return
        raise RuntimeError("The status page could not start. Another program may be using its port.")

    def watch(self) -> str:
        bot = self.root / "rlbot_bot"
        candidates = []
        home = Path.home()
        for base in (home, home / "Desktop", home / "Downloads", home / "Documents",
                     Path(os.environ.get("LOCALAPPDATA", str(home))),
                     Path(os.environ.get("ProgramFiles", "C:/Program Files"))):
            candidates.extend([base / "RLBotGUI" / "RLBotGUI.exe", base / "RLBot5" / "RLBotGUI.exe",
                               base / "Programs" / "RLBotGUI" / "RLBotGUI.exe", base / "RLBotGUI.exe"])
        launched = False
        if rt.WINDOWS:
            for c in candidates:
                if c.is_file():
                    try:
                        subprocess.Popen([str(c)], cwd=str(c.parent))
                        launched = True
                        break
                    except OSError:
                        pass
            open_path(bot)
        return (
            ("RLBot GUI and " if launched else "") + "The bot folder has been opened.\n\n"
            f"In RLBot GUI (v5), choose Add Bot Folder and select:\n{bot}\n\n"
            "Add FreestyleRL to an offline match and start it. "
            "The bot uses your latest saved checkpoint."
        )


def build_app(auto_resume: bool = False):
    import tkinter as tk
    from tkinter import messagebox

    class LauncherApp(tk.Tk):
        def __init__(self):
            super().__init__()
            self.c = Controller()
            self.events: queue.Queue = queue.Queue()
            self.busy = False
            self.title("Freestyle Bot")
            self.geometry("940x720")
            self.minsize(820, 650)
            self.configure(bg=BG)
            self.protocol("WM_DELETE_WINDOW", self.on_close)

            outer = tk.Frame(self, bg=BG)
            outer.pack(fill="both", expand=True, padx=26, pady=22)

            head = tk.Frame(outer, bg=BG)
            head.pack(fill="x", pady=(0, 18))
            left = tk.Frame(head, bg=BG)
            left.pack(side="left")
            tk.Label(left, text="Freestyle Bot", font=("Segoe UI", 26, "bold"), fg=TEXT, bg=BG).pack(anchor="w")
            tk.Label(left, text="Train your Rocket League bot and play it offline", font=("Segoe UI", 11),
                     fg=MUTED, bg=BG).pack(anchor="w")
            self.status = tk.Label(head, text="Ready", font=("Segoe UI", 11, "bold"), fg="#38bdf8",
                                   bg=CARD, padx=16, pady=9)
            self.status.pack(side="right", anchor="n")

            stats = tk.Frame(outer, bg=BG)
            stats.pack(fill="x", pady=(0, 16))
            self.values = {}
            cards = [("steps", "Total steps"), ("sps", "Steps / second"), ("stage", "Curriculum stage"),
                     ("games", "Games played")]
            for i, (key, label) in enumerate(cards):
                stats.columnconfigure(i, weight=1, uniform="cards")
                card = tk.Frame(stats, bg=CARD, highlightbackground="#233047", highlightthickness=1)
                card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0 if i == 3 else 6))
                tk.Label(card, text=label.upper(), font=("Segoe UI", 9, "bold"), fg=MUTED, bg=CARD).pack(anchor="w", padx=14, pady=(12, 2))
                v = tk.Label(card, text="0", font=("Segoe UI", 22, "bold"), fg=TEXT, bg=CARD)
                v.pack(anchor="w", padx=14)
                sub = tk.Label(card, text=" ", font=("Segoe UI", 9), fg=MUTED, bg=CARD, anchor="w")
                sub.pack(anchor="w", padx=14, pady=(0, 12))
                self.values[key] = (v, sub)

            buttons = tk.Frame(outer, bg=BG)
            buttons.pack(fill="x", pady=(0, 14))
            items = [
                ("setup", "Setup", "Install or repair", "#334155", self.run_setup),
                ("start", "Start Training", "Begin a new bot", "#2563eb", self.start_fresh),
                ("resume", "Resume", "Continue your latest bot", "#059669", self.resume),
                ("stop", "Stop", "Save checkpoint and stop", "#b91c1c", self.stop),
                ("status", "Open Status Page", "Live training dashboard", "#1e293b", self.open_dashboard),
                ("watch", "Watch Bot", "Play in RLBot offline", "#1e293b", self.watch_rlbot),
                ("update", "Update", "Install the latest version", "#1e293b", self.update_app),
                ("config", "Edit Rewards", "Change training settings", "#1e293b", self.edit_config),
            ]
            self.buttons = {}
            for col in range(4):
                buttons.columnconfigure(col, weight=1, uniform="buttons")
            for i, (key, title, subtitle, color, command) in enumerate(items):
                b = tk.Button(buttons, text=f"{title}\n{subtitle}", command=lambda fn=command: self.guard(fn),
                              font=("Segoe UI", 11, "bold"), fg="#ffffff", bg=color, activebackground=color,
                              activeforeground="#ffffff", disabledforeground="#64748b", relief="flat", bd=0,
                              cursor="hand2", height=3, pady=3, highlightthickness=0)
                b.grid(row=i // 4, column=i % 4, sticky="nsew",
                       padx=(0 if i % 4 == 0 else 6, 0 if i % 4 == 3 else 6), pady=5)
                self.buttons[key] = b

            mechanics = tk.Frame(outer, bg=CARD, highlightbackground="#233047", highlightthickness=1)
            mechanics.pack(fill="x", pady=(0, 14))
            self.mechanics = tk.Label(mechanics, text="", font=("Segoe UI", 10), fg=TEXT, bg=CARD,
                                      anchor="w", justify="left", padx=14, pady=12)
            self.mechanics.pack(fill="x")

            loghead = tk.Frame(outer, bg=BG)
            loghead.pack(fill="x")
            tk.Label(loghead, text="ACTIVITY", font=("Segoe UI", 9, "bold"), fg=MUTED, bg=BG).pack(side="left")
            for text, fn in [
                ("Open logs", self.open_logs),
                ("Evaluate checkpoints", self.run_eval),
            ]:
                tk.Button(loghead, text=text, command=lambda f=fn: self.guard(f), font=("Segoe UI", 9),
                          fg=MUTED, bg=BG, activeforeground=TEXT, activebackground=BG,
                          relief="flat", bd=0, cursor="hand2").pack(side="right", padx=(10, 0))
            self.log = tk.Text(outer, height=8, bg="#080b11", fg="#c5d2e4", insertbackground=TEXT,
                               relief="flat", bd=0, font=("Consolas", 9), padx=12, pady=10, wrap="word", state="disabled")
            self.log.pack(fill="both", expand=True, pady=(6, 10))

            self.version_label = tk.Label(outer, text=self.version_text(),
                     font=("Segoe UI", 9), fg="#64748b", bg=BG)
            self.version_label.pack(anchor="w")

            self.write("Ready. Your checkpoints are saved automatically while training.")
            self.log_offsets = {}
            threading.Thread(target=self.c.detect_existing, daemon=True).start()
            self.after(100, self.refresh)
            if auto_resume:
                self.after(800, lambda: self.guard(self.resume))

        def version_text(self):
            try:
                version = (self.c.root / "VERSION").read_text(encoding="utf-8-sig").strip()
            except OSError:
                version = rt.VERSION
            return f"Offline matches only  •  Bots are not allowed in online Rocket League     v{version or rt.VERSION}"

        def guard(self, fn):
            try:
                fn()
            except Exception as exc:
                self.write(str(exc))
                messagebox.showerror("Freestyle Bot", str(exc), parent=self)

        def write(self, text: str):
            self.log.configure(state="normal")
            self.log.insert("end", text.rstrip() + "\n")
            if int(self.log.index("end-1c").split(".")[0]) > 300:
                self.log.delete("1.0", "100.0")
            self.log.see("end")
            self.log.configure(state="disabled")

        def background(self, fn, success=None):
            if self.busy:
                raise RuntimeError("Please wait for the current action to finish.")
            self.busy = True

            def worker():
                try:
                    result = fn()
                    self.events.put(("done", result, success))
                except Exception as exc:
                    self.events.put(("error", str(exc), None))
            threading.Thread(target=worker, daemon=True).start()

        def run_setup(self):
            self.c.setup()
            self.write("Setup started. Installation progress appears in the setup log.")

        def start_fresh(self):
            self.c.ensure_idle()
            latest = self.c.latest_checkpoint()
            if latest is not None:
                if not messagebox.askyesno(
                    "Start a new bot?",
                    "You already have a trained bot. Choose Resume to keep training it.\n\n"
                    "Start a completely new bot? Your previous checkpoints will be moved to an archive folder.",
                    parent=self,
                ):
                    return
            self.c.train(resume=False)
            self.write("Starting a new training run...")

        def resume(self):
            self.c.ensure_idle()
            if self.c.latest_checkpoint() is None:
                if messagebox.askyesno("No checkpoint yet", "There is no saved checkpoint. Start a new training run?", parent=self):
                    self.c.train(resume=False)
                return
            self.c.train(resume=True)
            self.write("Resuming from the latest checkpoint...")

        def stop(self):
            if self.c.process is not None and self.c.process.poll() is None and self.c.kind == "training":
                pass
            elif self.c.process is not None and self.c.process.poll() is None:
                if self.c.kind in ("setup", "update"):
                    raise RuntimeError("Please wait for setup or the update to finish.")
                rt.kill_tree(self.c.process.pid)
                return

            def work():
                rt.stop_training(self.c.root, log=lambda m: self.events.put(("log", m, None)))
                self.c.external_pids = []
            self.background(work, lambda _: None)

        def open_dashboard(self):
            self.c.open_dashboard()

        def watch_rlbot(self):
            messagebox.showinfo("Watch Bot in RLBot v5", self.c.watch(), parent=self)

        def edit_config(self):
            path = self.c.root / "config.yaml"
            if rt.WINDOWS:
                subprocess.Popen(["notepad.exe", str(path)])
            else:
                open_path(path)

        def run_eval(self):
            self.c.launch("evaluation", [_python_exe(), "-u", str(self.c.root / "eval_league.py")], "evaluation.log")
            self.write("Evaluating saved checkpoints...")

        def open_logs(self):
            p = self.c.paths["data_dir"] / "logs"
            p.mkdir(parents=True, exist_ok=True)
            open_path(p)

        def update_app(self):
            if self.busy:
                raise RuntimeError("Please wait for the current action to finish.")
            if self.c.process is not None and self.c.process.poll() is None and self.c.kind in ("setup", "update"):
                raise RuntimeError("Please wait for setup or the update to finish.")
            if not rt.venv_python(self.c.root).exists():
                raise RuntimeError("Run Setup before updating.")
            was_training = self.c.running() and (self.c.kind == "training" or bool(self.c.external_pids))
            if not messagebox.askyesno(
                "Update Freestyle Bot",
                "Install the latest version now?\n\nRunning training will be stopped and saved. "
                "Your checkpoints, collision meshes, and settings will be kept."
                + ("\nTraining will resume after the update." if was_training else ""),
                parent=self,
            ):
                return
            # Launch the updater independently so it can replace this app and reopen it.
            # Use the bundled Python updater with a copied snapshot, so replacing files cannot affect it.
            import tempfile
            temp = Path(tempfile.mkdtemp(prefix="freestyle-gui-update-"))
            (temp / "scripts").mkdir()
            shutil.copy2(self.c.root / "scripts" / "update.py", temp / "scripts" / "update.py")
            shutil.copy2(self.c.root / "kit_runtime.py", temp / "kit_runtime.py")
            args = [_python_exe(), "-u", str(temp / "scripts" / "update.py"), "--yes",
                    "--reopen", "--root", str(self.c.root)]
            if was_training:
                args.append("--resume")
            rt.start_hidden(self.c.root, args, "update.log")
            self.destroy()

        def refresh(self):
            try:
                while True:
                    kind, value, callback = self.events.get_nowait()
                    if kind == "log":
                        self.write(value)
                    else:
                        self.busy = False
                        if kind == "error":
                            self.write("Error: " + value)
                            messagebox.showerror("Freestyle Bot", value, parent=self)
                        elif callback:
                            callback(value)
            except queue.Empty:
                pass

            s = rt.read_json(self.c.paths["data_dir"] / "training_stats.json")
            running = self.c.running()
            training = running and (self.c.kind == "training" or bool(self.c.external_pids))
            if self.busy:
                status = "Working..."
            elif training:
                status = "Training"
            elif running:
                status = {"setup": "Installing", "evaluation": "Evaluating"}.get(self.c.kind, "Working")
            elif not rt.venv_python(self.c.root).exists():
                status = "Setup needed"
            else:
                status = "Ready"
            self.status.configure(text=status, fg="#34d399" if training else "#38bdf8")

            elapsed = int(s.get("elapsed_seconds", 0) or 0)
            g = s.get("games", {}) or {}
            data = {
                "steps": (f"{int(s.get('cumulative_timesteps', 0)):,}", f"{float(s.get('ingame_hours', 0)):,.1f} hours simulated"),
                "sps": (f"{int(s.get('sps', 0)):,}", f"Session: {elapsed // 3600}h {(elapsed % 3600) // 60}m"),
                "stage": (f"{s.get('curriculum_stage', '-')}" + (" / 4" if s.get("curriculum_stage") else ""),
                          str(s.get("curriculum_label", "Not started")).split(": ", 1)[-1][:28]),
                "games": (f"{int(s.get('games_played', 0)):,}",
                          f"{int(g.get('games_1v1', 0)):,} matches · {int(g.get('games_drills', 0)):,} drills"),
            }
            for k, (value, sub) in data.items():
                self.values[k][0].configure(text=value)
                self.values[k][1].configure(text=sub)
            t = s.get("totals", {}) or {}
            self.mechanics.configure(text=(
                f"Flip resets  {int(t.get('flip_resets', 0)):,}      "
                f"Air touches  {int(t.get('air_touches', 0)):,}      "
                f"Wall takeoffs  {int(t.get('wall_takeoffs', 0)):,}      "
                f"Dashes  {int(t.get('dashes', 0)):,}      "
                f"Goals  {int(t.get('goals', 0)):,}      "
                f"Goals/game  {float(s.get('goals_per_game', 0)):.2f}"
                + "\n"
                + f"Combos:   Dribble to reset  {int((s.get('extra_totals') or {}).get('combo_dribble_reset', 0)):,}      "
                + f"Takeoff to dribble  {int((s.get('extra_totals') or {}).get('combo_takeoff_dribble', 0)):,}      "
                + f"Full takeoff chain  {int((s.get('extra_totals') or {}).get('combo_takeoff_chain', 0)):,}"
            ))
            for key in ("setup", "start", "resume"):
                self.buttons[key].configure(state="disabled" if running or self.busy else "normal")
            self.buttons["stop"].configure(state="normal" if running and not self.busy else "disabled")
            self.buttons["update"].configure(state="disabled" if self.busy else "normal")

            logs = {"training": "training.log", "setup": "setup.log", "evaluation": "evaluation.log"}
            name = logs.get(self.c.kind)
            candidates = [self.c.paths["data_dir"] / "logs" / name] if name else list(
                (self.c.paths["data_dir"] / "logs").glob("*.log"))
            candidates = [p for p in candidates if p.exists()]
            if candidates:
                latest = max(candidates, key=lambda p: p.stat().st_mtime)
                try:
                    size = latest.stat().st_size
                    previous = self.log_offsets.get(str(latest))
                    if previous is None:
                        offset = max(0, size - 2500)
                    elif size < previous:
                        offset = 0
                    else:
                        offset = previous
                    if size != previous:
                        with latest.open("rb") as f:
                            f.seek(offset)
                            raw = f.read()
                        end = raw.rfind(b"\n")
                        if end >= 0:
                            raw = raw[:end + 1]
                            self.log_offsets[str(latest)] = offset + len(raw)
                            lines = raw.decode("utf-8", errors="replace").replace("\r", "\n").splitlines()
                            lines = [line for line in lines if line.strip()]
                            if lines:
                                self.write("\n".join(lines[-30:]))
                except OSError:
                    pass

            if self.c.process is not None and self.c.process.poll() is not None:
                code = self.c.process.returncode
                kind = self.c.kind
                self.c.process = None
                self.c.kind = ""
                self.write(f"{kind.capitalize()} finished." if code == 0 else f"{kind.capitalize()} stopped with exit code {code}. See the logs for details.")
                if code != 0 and kind == "setup":
                    messagebox.showwarning("Setup", "Setup did not finish. Open the logs to see why, then click Setup to retry.", parent=self)
            self.version_label.configure(text=self.version_text())
            self.after(1000, self.refresh)

        def on_close(self):
            if self.c.process is not None and self.c.process.poll() is None and self.c.kind == "setup":
                messagebox.showinfo("Setup running", "Please wait for setup to finish before closing the app.", parent=self)
                return
            if self.c.running():
                answer = messagebox.askyesnocancel(
                    "Close Freestyle Bot",
                    "Training is still running.\n\nYes: save and stop training, then close.\n"
                    "No: keep training in the background and close.\nCancel: stay here.",
                    parent=self,
                )
                if answer is None:
                    return
                if answer:
                    self.background(lambda: rt.stop_training(self.c.root), lambda _: self.destroy())
                    return
            self.destroy()

    return LauncherApp()


def console_fallback() -> None:
    c = Controller()
    c.detect_existing()
    if rt.WINDOWS and (sys.stdout is None or not sys.stdout.isatty()):
        # The GUI launcher has no console; open one for the fallback menu.
        import ctypes
        ctypes.windll.kernel32.AllocConsole()
        sys.stdin = open("CONIN$", "r", encoding="utf-8")
        sys.stdout = open("CONOUT$", "w", encoding="utf-8", buffering=1)
        sys.stderr = sys.stdout
    while True:
        s = rt.read_json(c.paths["data_dir"] / "training_stats.json")
        print("\nFreestyle Bot - fallback menu")
        print(f"Steps: {int(s.get('cumulative_timesteps', 0)):,} | SPS: {int(s.get('sps', 0)):,} | "
              f"{s.get('curriculum_label', 'Not started')} | Games: {int(s.get('games_played', 0)):,}")
        print("1 Setup | 2 Start new training | 3 Resume | 4 Status page | 5 Watch bot | 6 Update | 7 Stop | 0 Exit")
        try:
            choice = input("> ").strip()
            if choice == "0":
                return
            if choice == "1":
                c.setup()
            elif choice == "2":
                if c.latest_checkpoint() is None or input("Start a new bot? Previous checkpoints will be archived. [y/N] ").lower() == "y":
                    c.train(False)
            elif choice == "3":
                if c.latest_checkpoint() is None:
                    print("No checkpoint found. Choose 2 to start training.")
                else:
                    c.train(True)
            elif choice == "4":
                c.open_dashboard()
            elif choice == "5":
                print(c.watch())
            elif choice == "6":
                subprocess.call([_python_exe(), str(PROJECT_ROOT / "scripts" / "update.py")], cwd=str(PROJECT_ROOT))
            elif choice == "7":
                rt.stop_training(PROJECT_ROOT)
                c.external_pids = []
        except (EOFError, KeyboardInterrupt):
            return
        except Exception as exc:
            print(f"Error: {exc}")


def main() -> None:
    if "--self-test" in sys.argv:
        # Used by the Windows build to verify that the packaged app contains its dependencies.
        import tkinter
        from src.dashboard import HTML_PAGE
        if not HTML_PAGE or tkinter is None:
            raise SystemExit(1)
        return
    if "--fallback" in sys.argv:
        console_fallback()
        return

    # Prefer the installed, up-to-date app code after future updates.
    if FROZEN:
        pyw = PROJECT_ROOT / ".venv" / "Scripts" / "pythonw.exe"
        script = PROJECT_ROOT / "launcher_gui.py"
        if pyw.exists() and script.exists():
            try:
                check = subprocess.run([str(pyw.with_name("python.exe")), "-c", "import tkinter"],
                                       creationflags=rt.NO_WINDOW, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       timeout=10)
                if check.returncode == 0:
                    p = subprocess.Popen([str(pyw), str(script), "--from-exe", *sys.argv[1:]],
                                         cwd=str(PROJECT_ROOT), env=rt.env(PROJECT_ROOT))
                    try:
                        code = p.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        return
                    if code == 0:
                        return
            except Exception:
                pass

    try:
        app = build_app(auto_resume="--resume" in sys.argv)
        app.mainloop()
    except Exception:
        try:
            logs = PROJECT_ROOT / "data" / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            with (logs / "launcher.log").open("a", encoding="utf-8") as f:
                f.write(traceback.format_exc())
        except OSError:
            pass
        if "--from-exe" in sys.argv:
            raise SystemExit(2)
        console_fallback()


if __name__ == "__main__":
    main()
