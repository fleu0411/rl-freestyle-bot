"""Combined Freestyle + Movement + General SSL RewardFunction with space awareness, zero-sum blending, and annealing."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from rlgym.api import RewardFunction
from rlgym.rocket_league.api import GameState

from .. import event_bus
from .freestyle import FreestyleRewards
from .general import GeneralRewards
from .helpers import compute_space_multipliers
from .movement import MovementRewards

# Dense shaping keys that gently anneal down as cumulative timesteps increase
ANNEALED_KEYS = {
    "velocity_ball_to_goal",
    "touch_quality",
    "boost_pickup",
    "supersonic_speed",
    "air_dribble",
    "combo_takeoff_dribble",
}

# Competitive keys eligible for zero-sum opponent blending
ZERO_SUM_KEYS = {
    "goal_scored",
    "velocity_ball_to_goal",
    "touch_quality",
    "demo_opponent",
    "safe_clear_under_pressure",
}


# Defaults also apply when an older config is loaded directly.
NEW_REWARD_DEFAULTS = {
    "wall_takeoff_air_touch": 1.20,
    "empty_wall_jump": -0.15,
    "combo_dribble_reset": 3.0,
    "combo_takeoff_dribble": 0.8,
    "combo_takeoff_chain": 4.0,
}


class FreestyleRewardSystem(RewardFunction[Any, GameState, float]):
    """Master RLGym v2 RewardFunction driven entirely by config.yaml."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        progress_file: str | Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.weights: Dict[str, float] = {
            k: float(v) for k, v in {**NEW_REWARD_DEFAULTS, **cfg.get("rewards", {})}.items()
        }
        self.space_cfg: Dict[str, Any] = cfg.get("space_awareness", {})
        self.schedule_cfg: Dict[str, Any] = cfg.get("reward_schedule", {})
        action_repeat = int(cfg.get("environment", {}).get("action_repeat", 8))
        self.step_dt = action_repeat / 120.0

        self.progress_file = Path(progress_file) if progress_file else None
        self._cached_ts: int = 0
        self._ts_poll_counter: int = 0

        self.general = GeneralRewards(step_dt=self.step_dt)
        self.movement = MovementRewards(step_dt=self.step_dt)
        self.freestyle = FreestyleRewards(step_dt=self.step_dt, wall_cfg=cfg.get('wall_takeoff_detection', {}))

    def _get_cumulative_timesteps(self) -> int:
        if self.progress_file is None:
            return self._cached_ts
        # Poll disk only once every 200 steps to keep worker overhead ~0
        self._ts_poll_counter += 1
        if self._ts_poll_counter % 200 == 1 and self.progress_file.exists():
            try:
                data = json.loads(self.progress_file.read_text(encoding="utf-8"))
                self._cached_ts = int(data.get("cumulative_timesteps", self._cached_ts))
            except Exception:
                pass
        return self._cached_ts

    def get_shaping_anneal_factor(self, timesteps: int | None = None) -> float:
        """Compute current dense-shaping multiplier in [shaping_min_factor, 1.0]."""
        if not self.schedule_cfg.get("anneal_enabled", True):
            return 1.0
        ts = self._get_cumulative_timesteps() if timesteps is None else timesteps
        start = float(self.schedule_cfg.get("anneal_start_ts", 50_000_000))
        end = float(self.schedule_cfg.get("anneal_end_ts", 500_000_000))
        min_f = float(self.schedule_cfg.get("shaping_min_factor", 0.35))
        if ts <= start:
            return 1.0
        if ts >= end or end <= start:
            return min_f
        frac = (ts - start) / (end - start)
        return float(1.0 - frac * (1.0 - min_f))

    def reset(
        self,
        agents: List[Any],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        self._episode_counted = False
        self.general.reset(initial_state)
        self.movement.reset(initial_state)
        self.freestyle.reset(initial_state)
        shared_info["freestyle_events"] = {
            "flip_reset": 0,
            "multi_reset": 0,
            "wall_takeoff": 0,
            "musty": 0,
            "maktuf": 0,
            "arsenal": 0,
            "wave_dash": 0,
            "zap_dash": 0,
            "wall_dash": 0,
            "chain_dash": 0,
            "half_flip": 0,
            "freestyle_goal": 0,
        }

    def get_rewards(
        self,
        agents: List[Any],
        state: GameState,
        is_terminated: Dict[Any, bool],
        is_truncated: Dict[Any, bool],
        shared_info: Dict[str, Any],
    ) -> Dict[Any, float]:
        anneal = self.get_shaping_anneal_factor()
        zs_weight = float(self.schedule_cfg.get("zero_sum_opponent_weight", 0.35))

        freestyle_mults: Dict[Any, float] = {}
        pressure_mults: Dict[Any, float] = {}
        for aid in agents:
            _, fs_m, p_m = compute_space_multipliers(aid, state, self.space_cfg)
            freestyle_mults[aid] = fs_m
            pressure_mults[aid] = p_m

        gen_terms = self.general.compute(state, pressure_mults)
        mov_terms, mov_events = self.movement.compute(state)
        fs_terms, fs_events = self.freestyle.compute(state, freestyle_mults)

        # Accumulate event counters in shared_info for metrics logging
        ev_totals = shared_info.setdefault("freestyle_events", {})
        for ev_dict in (mov_events, fs_events):
            for aid_ev in ev_dict.values():
                for k, v in aid_ev.items():
                    ev_totals[k] = ev_totals.get(k, 0) + int(v)

        event_bus.publish(state, mov_events, fs_events)
        terminated = any(is_terminated.values())
        truncated = any(is_truncated.values())
        if (terminated or truncated) and not getattr(self, "_episode_counted", False):
            event_bus.publish_game(shared_info, terminated)
            self._episode_counted = True

        # Compute raw weighted individual rewards & zero-sum subtotals
        raw_total: Dict[Any, float] = {}
        comp_total: Dict[Any, float] = {}
        breakdown: Dict[Any, Dict[str, float]] = {}

        for aid in agents:
            merged: Dict[str, float] = {}
            merged.update(gen_terms.get(aid, {}))
            merged.update(mov_terms.get(aid, {}))
            merged.update(fs_terms.get(aid, {}))

            total = 0.0
            comp = 0.0
            weighted_map: Dict[str, float] = {}
            for key, raw_val in merged.items():
                w = self.weights.get(key, 0.0)
                if w == 0.0 or raw_val == 0.0:
                    continue
                eff_w = w * anneal if key in ANNEALED_KEYS else w
                val = float(raw_val * eff_w)
                weighted_map[key] = val
                total += val
                if key in ZERO_SUM_KEYS:
                    comp += val

            raw_total[aid] = total
            comp_total[aid] = comp
            breakdown[aid] = weighted_map

        # Apply zero-sum opponent blending on competitive terms
        final_rewards: Dict[Any, float] = {}
        for aid in agents:
            car = state.cars[aid]
            opp_comps = [
                comp_total[oid]
                for oid in agents
                if oid != aid and state.cars[oid].team_num != car.team_num
            ]
            opp_term = float(np.mean(opp_comps)) if opp_comps else 0.0
            final_rewards[aid] = float(raw_total[aid] - zs_weight * opp_term)

        shared_info["reward_breakdown"] = breakdown
        return final_rewards
