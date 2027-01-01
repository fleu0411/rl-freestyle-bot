"""MetricsLogger that updates local live dashboard JSON + progress.json (wandb optional & off by default)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from rlgym.rocket_league.api import GameState
from rlgym_ppo.util import MetricsLogger

from . import event_bus
from .checkpoint_utils import find_latest_checkpoint
from .curriculum import get_stage_info
from .rewards.helpers import safe_norm


EXTRA_KEYS = (
    "wall_takeoff_air_touch", "empty_wall_jump", "wave_dash", "zap_dash",
    "wall_dash", "chain_dash", "half_flip", "musty", "maktuf", "arsenal",
    "combo_dribble_reset", "combo_takeoff_dribble", "combo_takeoff_chain",
) + event_bus.GAME_KEYS


class FreestyleMetricsLogger(MetricsLogger):
    """
    Collects per-step mechanic & game telemetry across all workers and writes
    live stats to data/training_stats.json + data/progress.json for the local
    dashboard, curriculum progression, and reward annealing.
    """

    def __init__(
        self,
        cfg: Dict[str, Any],
        data_dir: Path,
        checkpoints_dir: Path,
        forced_stage: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir = Path(checkpoints_dir)
        self.forced_stage = forced_stage
        self.action_repeat = int(cfg.get("environment", {}).get("action_repeat", 8))

        self.start_wall_time = time.time()
        self.last_wall_time = self.start_wall_time
        self.last_timesteps = 0
        self.history: List[Dict[str, Any]] = []

        self.totals: Dict[str, int] = {
            "flip_resets": 0,
            "air_touches": 0,
            "wall_takeoffs": 0,
            "dashes": 0,
            "goals": 0,
        }

        self.__init_extra()
        self.stats_path = self.data_dir / "training_stats.json"
        self.progress_path = self.data_dir / "progress.json"
        self.games = {k: 0 for k in event_bus.GAME_KEYS}
        self.tracked_goals = 0
        # Persist cumulative counters across sessions. Old v1.0.0 mechanic counters
        # used loose detectors, so v1.0.1 starts a clean set of strict counters.
        try:
            previous = json.loads(self.stats_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = {}
        if isinstance(previous, dict) and previous.get("persistent_counters"):
            for k in self.totals:
                self.totals[k] = int(previous.get("totals", {}).get(k, 0))
            for k in self.extra_totals:
                self.extra_totals[k] = int(previous.get("extra_totals", {}).get(k, 0))
            for k in self.games:
                self.games[k] = int(previous.get("games", {}).get(k, 0))
            self.tracked_goals = int(previous.get("tracked_goals", 0))
            self.elapsed_before = float(previous.get("elapsed_seconds", 0))
        else:
            self.elapsed_before = 0.0

    def __init_extra(self):
        self.extra_totals = {k: 0 for k in EXTRA_KEYS}

    def __getstate__(self) -> Dict[str, Any]:
        # Workers only collect events. Keep their copy small because rlgym-ppo
        # sends the initialization message through a 4096-byte datagram buffer.
        return {}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)

    def _collect_metrics(self, game_state: GameState) -> list:
        # Only count events emitted by the same reward detector that trains the bot.
        # The buffer survives the automatic reset that occurs before collection on a terminal step.
        ev = event_bus.consume() or {k: 0 for k in event_bus.KEYS}
        cars = list(game_state.cars.values())
        avg_speed = float(np.mean([safe_norm(c.physics.linear_velocity) for c in cars])) if cars else 0.0
        ball_z = float(game_state.ball.position[2])
        dashes = ev["wave_dash"] + ev["zap_dash"] + ev["wall_dash"]
        return [np.array(
            [avg_speed, ball_z, ev["air_touch"], ev["flip_reset"], ev["wall_takeoff"], dashes, ev["goal"]]
            + [ev[k] for k in EXTRA_KEYS],
            dtype=np.float32,
        )]

    def report_metrics(self, collected_metrics, wandb_run, cumulative_timesteps):
        all_reports = []
        for serialized_metrics in collected_metrics:
            metrics_arrays = []
            i = 0
            while i < len(serialized_metrics):
                n_shape = int(serialized_metrics[i])
                n_values_in_metric = 1
                i += 1
                for arg in serialized_metrics[i : i + n_shape]:
                    n_values_in_metric *= int(arg)
                metric = serialized_metrics[i + n_shape : i + n_shape + n_values_in_metric]
                metrics_arrays.append(metric)
                i = i + n_shape + n_values_in_metric
            all_reports.append(metrics_arrays)

        self._report_metrics(all_reports, wandb_run, cumulative_timesteps)

    def _report_metrics(self, collected_metrics, wandb_run, cumulative_timesteps):
        now = time.time()
        dt = max(1e-3, now - self.last_wall_time)
        delta_ts = max(0, int(cumulative_timesteps) - self.last_timesteps)
        sps = delta_ts / dt
        elapsed_s = now - self.start_wall_time

        self.last_wall_time = now
        self.last_timesteps = int(cumulative_timesteps)

        ingame_hours = (int(cumulative_timesteps) * self.action_repeat) / (120.0 * 3600.0)

        rows = [m[0] for m in collected_metrics if len(m) > 0 and len(m[0]) >= 7]
        if rows:
            arr = np.vstack(rows)
            avg_speed = float(np.mean(arr[:, 0]))
            avg_ball_z = float(np.mean(arr[:, 1]))
            air_touches_iter = int(np.sum(arr[:, 2]))
            resets_iter = int(np.sum(arr[:, 3]))
            wall_iter = int(np.sum(arr[:, 4]))
            dashes_iter = int(np.sum(arr[:, 5]))
            goals_iter = int(np.sum(arr[:, 6]))
        else:
            avg_speed = avg_ball_z = 0.0
            air_touches_iter = resets_iter = wall_iter = dashes_iter = goals_iter = 0

        self.totals["air_touches"] += air_touches_iter
        self.totals["flip_resets"] += resets_iter
        self.totals["wall_takeoffs"] += wall_iter
        self.totals["dashes"] += dashes_iter
        self.totals["goals"] += goals_iter

        self.tracked_goals += goals_iter
        if rows and arr.shape[1] >= 7 + len(EXTRA_KEYS):
            sums = np.sum(arr[:, 7:7 + len(EXTRA_KEYS)], axis=0)
            for k, value in zip(EXTRA_KEYS, sums):
                self.extra_totals[k] += int(value)
        elif rows:
            for k_i, k in enumerate(EXTRA_KEYS):
                self.extra_totals[k] += int(sum(float(m[7 + k_i]) for m in rows if len(m) > 7 + k_i))

        for k in self.games:
            self.games[k] = self.extra_totals.get(k, 0)

        stage_num, _, stage_label = get_stage_info(
            int(cumulative_timesteps),
            self.cfg.get("curriculum", {}),
            forced_stage=self.forced_stage,
        )

        latest_ckpt = find_latest_checkpoint(self.checkpoints_dir)
        avg_reward = 0.0
        latest_ckpt_str = "None yet"
        if latest_ckpt is not None:
            latest_ckpt_str = f"{latest_ckpt.timesteps:,} ({latest_ckpt.path.name})"
            avg_reward = float(latest_ckpt.bookkeeping.get("policy_average_reward", 0.0))

        point = {
            "t": round(elapsed_s, 1),
            "timesteps": int(cumulative_timesteps),
            "sps": round(sps, 1),
            "avg_reward": round(avg_reward, 4),
            "avg_speed": round(avg_speed, 1),
            "avg_ball_z": round(avg_ball_z, 1),
            "flip_resets": resets_iter,
            "air_touches": air_touches_iter,
            "goals": goals_iter,
        }
        self.history.append(point)
        if len(self.history) > 300:
            self.history = self.history[-300:]

        payload = {
            "updated_at": now,
            "status": "running",
            "cumulative_timesteps": int(cumulative_timesteps),
            "sps": round(sps, 1),
            "ingame_hours": round(ingame_hours, 2),
            "elapsed_seconds": round(elapsed_s, 1),
            "curriculum_stage": stage_num,
            "curriculum_label": stage_label,
            "avg_reward": round(avg_reward, 4),
            "avg_car_speed": round(avg_speed, 1),
            "avg_ball_height": round(avg_ball_z, 1),
            "latest_checkpoint": latest_ckpt_str,
            "totals": dict(self.totals),
            "extra_totals": dict(self.extra_totals),
            "persistent_counters": True,
            "games": dict(self.games),
            "games_played": self.games["games"],
            "tracked_goals": self.tracked_goals,
            "goals_per_game": round(self.tracked_goals / self.games["games"], 3) if self.games["games"] else 0.0,
            "detector_version": "1.0.1",
            "recent": {
                "flip_resets": resets_iter,
                "air_touches": air_touches_iter,
                "wall_takeoffs": wall_iter,
                "dashes": dashes_iter,
                "goals": goals_iter,
            },
            "history": self.history,
        }

        try:
            self.progress_path.write_text(
                json.dumps({"cumulative_timesteps": int(cumulative_timesteps), "stage": stage_num}),
                encoding="utf-8",
            )
            text = json.dumps(payload, indent=2)
            tmp = self.stats_path.with_suffix(".json.tmp")
            tmp.write_text(text, encoding="utf-8")
            try:
                os.replace(tmp, self.stats_path)
            except PermissionError:
                # Windows may briefly lock the file while the dashboard reads it.
                self.stats_path.write_text(text, encoding="utf-8")
        except Exception:
            pass

        print(
            f"[Stage {stage_num}] Steps: {int(cumulative_timesteps):,} | "
            f"SPS: {sps:,.0f} | Sim: {ingame_hours:,.1f}h | "
            f"AirTouches: {air_touches_iter} | Resets: {resets_iter} | "
            f"WallTakeoffs: {wall_iter} | Dashes: {dashes_iter} | Goals: {goals_iter}"
        )

        if wandb_run is not None:
            wandb_run.log(
                {
                    "custom/sps": sps,
                    "custom/ingame_hours": ingame_hours,
                    "custom/curriculum_stage": stage_num,
                    "custom/avg_car_speed": avg_speed,
                    "custom/avg_ball_height": avg_ball_z,
                    "custom/flip_resets": resets_iter,
                    "custom/air_touches": air_touches_iter,
                    "custom/wall_takeoffs": wall_iter,
                    "custom/dashes": dashes_iter,
                    "custom/goals": goals_iter,
                },
                step=int(cumulative_timesteps),
            )
