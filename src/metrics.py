"""MetricsLogger that updates local live dashboard JSON + progress.json (wandb optional & off by default)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from rlgym.rocket_league.api import GameState
from rlgym_ppo.util import MetricsLogger

from .checkpoint_utils import find_latest_checkpoint
from .curriculum import get_stage_info
from .rewards.helpers import is_on_arena_surface, is_on_wall, safe_norm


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

        self.stats_path = self.data_dir / "training_stats.json"
        self.progress_path = self.data_dir / "progress.json"

    def _collect_metrics(self, game_state: GameState) -> list:
        cars = list(game_state.cars.values())
        if not cars:
            return [np.zeros(7, dtype=np.float32)]

        avg_speed = float(np.mean([safe_norm(c.physics.linear_velocity) for c in cars]))
        ball_z = float(game_state.ball.position[2])
        air_touch = 0.0
        flip_reset_proxy = 0.0
        wall_air_proxy = 0.0
        dash_proxy = 0.0
        goal = 1.0 if game_state.goal_scored else 0.0

        for c in cars:
            pos = c.physics.position
            dist_ball = safe_norm(pos - game_state.ball.position)
            if not c.on_ground and c.ball_touches > 0 and pos[2] > 220.0 and ball_z > 250.0:
                air_touch += 1.0
            wheels = int(sum(c.wheels_with_contact)) if hasattr(c, "wheels_with_contact") else 0
            if not is_on_arena_surface(c) and wheels >= 4 and dist_ball < 260.0 and pos[2] > 220.0:
                flip_reset_proxy += 1.0
            if (is_on_wall(c) or abs(float(pos[0])) > 3500.0) and pos[2] > 300.0 and dist_ball < 550.0:
                wall_air_proxy += 1.0
            if c.on_ground and c.is_flipping and safe_norm(c.physics.linear_velocity) > 1100.0:
                dash_proxy += 1.0

        return [
            np.array(
                [avg_speed, ball_z, air_touch, flip_reset_proxy, wall_air_proxy, dash_proxy, goal],
                dtype=np.float32,
            )
        ]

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
            self.stats_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

        print(
            f"[Stage {stage_num}] Steps: {int(cumulative_timesteps):,} | "
            f"SPS: {sps:,.0f} | Sim: {ingame_hours:,.1f}h | "
            f"AirTouches: {air_touches_iter} | Resets: {resets_iter} | "
            f"Dashes: {dashes_iter} | Goals: {goals_iter}"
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
