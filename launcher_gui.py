"""
One-click dark-mode GUI launcher for the RL Freestyle Bot Training Kit.
Launched by Start.bat on Windows (zero extra dependencies — uses Python's built-in tkinter).
"""
from __future__ import annotations

import os
import subprocess
import sys
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import messagebox

PROJECT_ROOT = Path(__file__).resolve().parent


def _python_exe() -> str:
    venv_win = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    venv_nix = PROJECT_ROOT / ".venv" / "bin" / "python"
    if venv_win.exists():
        return str(venv_win)
    if venv_nix.exists():
        return str(venv_nix)
    return sys.executable


def _spawn_console(cmd: list[str], title: str) -> None:
    if os.name == "nt":
        subprocess.Popen(["cmd", "/k", "title", title, "&&", *cmd], cwd=str(PROJECT_ROOT), creationflags=subprocess.CREATE_NEW_CONSOLE)
    else:
        subprocess.Popen(cmd, cwd=str(PROJECT_ROOT))


class LauncherApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("RL Freestyle Bot — Training Kit")
        self.geometry("500x560")
        self.configure(bg="#0b0f17")
        self.resizable(False, False)

        tk.Label(
            self,
            text="RL Freestyle Bot",
            font=("Segoe UI", 20, "bold"),
            fg="#e6edf7",
            bg="#0b0f17",
        ).pack(pady=(22, 4))

        tk.Label(
            self,
            text="Offline RLBot v5 + RLGym v2 Freestyle & SSL Training Kit",
            font=("Segoe UI", 10),
            fg="#8ea1bd",
            bg="#0b0f17",
        ).pack(pady=(0, 18))

        self._btn("1. Install / Run Setup (CUDA + Meshes)", "#2563eb", self.run_setup)
        self._btn("2. Start / Resume Training", "#059669", self.start_resume)
        self._btn("3. Open Live Training Dashboard", "#0284c7", self.open_dashboard)
        self._btn("4. Watch Bot in RLBot v5 (Bot Folder)", "#7c3aed", self.watch_rlbot)
        self._btn("5. Edit Rewards & Settings (config.yaml)", "#334155", self.edit_config)
        self._btn("6. Run Self-Play ELO League Eval", "#475569", self.run_eval)
        self._btn("Start Fresh Training (Ignore Checkpoints)", "#991b1b", self.start_fresh)

        tk.Label(
            self,
            text="Offline matches only. Bots are not allowed in online Rocket League.",
            font=("Segoe UI", 9),
            fg="#64748b",
            bg="#0b0f17",
        ).pack(side="bottom", pady=14)

    def _btn(self, text: str, color: str, cmd) -> None:
        b = tk.Button(
            self,
            text=text,
            command=cmd,
            font=("Segoe UI", 11, "bold"),
            fg="#ffffff",
            bg=color,
            activebackground=color,
            activeforeground="#ffffff",
            relief="flat",
            cursor="hand2",
            width=38,
            height=2,
        )
        b.pack(pady=6)

    def run_setup(self) -> None:
        setup_bat = PROJECT_ROOT / "setup.bat"
        if os.name == "nt" and setup_bat.exists():
            _spawn_console([str(setup_bat)], "RL Freestyle Bot Setup")
        else:
            messagebox.showinfo("Setup", "Run setup.ps1 on Windows to install CUDA PyTorch and dump RocketSim meshes.")

    def start_resume(self) -> None:
        _spawn_console([_python_exe(), "train.py", "--resume", "--open-dashboard"], "RL Freestyle Bot Training")

    def start_fresh(self) -> None:
        if messagebox.askyesno("Start Fresh", "Start a brand-new training run? Existing checkpoints stay saved unless overwritten."):
            _spawn_console([_python_exe(), "train.py", "--fresh", "--open-dashboard"], "RL Freestyle Bot Training (Fresh)")

    def open_dashboard(self) -> None:
        webbrowser.open("http://127.0.0.1:8765")

    def edit_config(self) -> None:
        cfg_path = PROJECT_ROOT / "config.yaml"
        if os.name == "nt":
            os.startfile(str(cfg_path))
        else:
            subprocess.Popen(["xdg-open", str(cfg_path)])

    def run_eval(self) -> None:
        _spawn_console([_python_exe(), "eval_league.py"], "RL Freestyle Bot League Eval")

    def watch_rlbot(self) -> None:
        bot_dir = PROJECT_ROOT / "rlbot_bot"
        if os.name == "nt":
            os.startfile(str(bot_dir))
        messagebox.showinfo(
            "Watch Bot in RLBot v5",
            "1. Open RLBotGUI (RLBot v5) while Rocket League is installed.\n"
            f"2. Click 'Add Bot Folder' and select:\n   {bot_dir}\n"
            "3. Add 'FreestyleRL' to an offline 1v1 match and click Start Match!\n\n"
            "The bot automatically loads your latest saved checkpoint.",
        )


if __name__ == "__main__":
    LauncherApp().run() if hasattr(LauncherApp, "run") else LauncherApp().mainloop()
