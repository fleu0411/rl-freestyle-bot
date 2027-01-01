"""Staged curriculum StateMutator: shifts from ground/movement -> aerials/walls -> freestyle -> SSL 1v1."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rlgym.api import StateMutator
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence


def _euler_to_quat(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """Convert Rocket League Euler angles (pitch, yaw, roll in radians) to quaternion [w, x, y, z]."""
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.array([w, x, y, z], dtype=np.float32)


def _set_car_pose(
    car: Any,
    pos: List[float],
    vel: List[float],
    pitch: float = 0.0,
    yaw: float = 0.0,
    roll: float = 0.0,
    boost: float = 100.0,
) -> None:
    car.physics.position = np.array(pos, dtype=np.float32)
    car.physics.linear_velocity = np.array(vel, dtype=np.float32)
    car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
    car.physics.quaternion = _euler_to_quat(pitch, yaw, roll)
    car.boost_amount = float(np.clip(boost, 0.0, 100.0))


def _set_ball(state: GameState, pos: List[float], vel: List[float]) -> None:
    state.ball.position = np.array(pos, dtype=np.float32)
    state.ball.linear_velocity = np.array(vel, dtype=np.float32)
    state.ball.angular_velocity = np.zeros(3, dtype=np.float32)


def get_stage_info(timesteps: int, curr_cfg: Dict[str, Any], forced_stage: Optional[int] = None) -> Tuple[int, str, str]:
    """Return (stage_number 1..4, stage_key, human_label)."""
    if forced_stage in (1, 2, 3, 4):
        stage = forced_stage
    else:
        s2 = int(curr_cfg.get("stage_2_start_ts", 25_000_000))
        s3 = int(curr_cfg.get("stage_3_start_ts", 100_000_000))
        s4 = int(curr_cfg.get("stage_4_start_ts", 350_000_000))
        if timesteps < s2:
            stage = 1
        elif timesteps < s3:
            stage = 2
        elif timesteps < s4:
            stage = 3
        else:
            stage = 4

    mapping = {
        1: ("stage_1_ground_and_movement", "Stage 1: Ground Play, Recoveries & Dashes"),
        2: ("stage_2_aerials_and_walls", "Stage 2: Aerials & Wall Takeoffs"),
        3: ("stage_3_freestyle_focus", "Stage 3: Freestyle, Multi-Resets & Mustys"),
        4: ("stage_4_ssl_complete", "Stage 4: SSL 1v1 + Space-Aware Freestyle"),
    }
    key, label = mapping[stage]
    return stage, key, label


class FreestyleCurriculumMutator(StateMutator[GameState]):
    """
    Sets up diverse, realistic Rocket League training scenarios and shifts their
    probabilities smoothly through 4 curriculum stages as training progresses.
    """

    def __init__(
        self,
        cfg: Dict[str, Any],
        progress_file: str | Path | None = None,
        forced_stage: Optional[int] = None,
    ) -> None:
        self.cfg = cfg
        self.curr_cfg = cfg.get("curriculum", {})
        self.progress_file = Path(progress_file) if progress_file else None
        self.forced_stage = forced_stage
        self._kickoff = KickoffMutator()
        self._cached_ts = 0
        self._poll_counter = 0

    def _get_timesteps(self) -> int:
        if self.progress_file is None:
            return self._cached_ts
        self._poll_counter += 1
        if self._poll_counter % 20 == 1 and self.progress_file.exists():
            try:
                data = json.loads(self.progress_file.read_text(encoding="utf-8"))
                self._cached_ts = int(data.get("cumulative_timesteps", self._cached_ts))
            except Exception:
                pass
        return self._cached_ts

    def _choose_scenario(self) -> Tuple[str, int, str]:
        ts = self._get_timesteps()
        stage_num, stage_key, stage_label = get_stage_info(ts, self.curr_cfg, self.forced_stage)
        if not self.curr_cfg.get("enabled", True):
            return "kickoff", stage_num, stage_label

        stages = self.curr_cfg.get("stages", {})
        probs_map: Dict[str, float] = stages.get(stage_key, {"kickoff": 1.0})
        names = list(probs_map.keys())
        weights = [max(0.0, float(probs_map[n])) for n in names]
        total = sum(weights)
        if total <= 0:
            return "kickoff", stage_num, stage_label
        choice = random.choices(names, weights=weights, k=1)[0]
        return choice, stage_num, stage_label

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        scenario, stage_num, stage_label = self._choose_scenario()
        shared_info["curriculum_stage"] = stage_num
        shared_info["curriculum_label"] = stage_label
        shared_info["scenario"] = scenario

        # Always start from a clean kickoff baseline so boost pads / timers are valid
        self._kickoff.apply(state, shared_info)

        if scenario == "kickoff":
            return

        cars = list(state.cars.values())
        if not cars:
            return

        attacker = random.choice(cars)
        attack_sign = 1.0 if attacker.team_num == common_values.BLUE_TEAM else -1.0
        side = random.choice([-1.0, 1.0])

        if scenario == "ground_dribble_recovery":
            self._setup_ground_dribble_recovery(state, cars, attacker, attack_sign, side)
        elif scenario == "wall_roll_setup":
            self._setup_wall_roll(state, cars, attacker, attack_sign, side)
        elif scenario == "wall_under_ball":
            self._setup_wall_under_ball(state, cars, attacker, attack_sign, side)
        elif scenario == "air_dribble_setup":
            self._setup_air_dribble(state, cars, attacker, attack_sign, side)
        elif scenario == "high_aerial_reset":
            self._setup_high_aerial_reset(state, cars, attacker, attack_sign, side)

    def _place_defenders(self, cars: List[Any], attacker: Any, attack_sign: float, far_space: bool) -> None:
        for car in cars:
            if car is attacker:
                continue
            if car.team_num == attacker.team_num:
                _set_car_pose(car, [random.uniform(-1200, 1200), -attack_sign * 2200, 17.0], [0, 0, 0], yaw=attack_sign * math.pi / 2, boost=60.0)
            else:
                if far_space:
                    dy = attack_sign * random.uniform(3300.0, 4600.0)
                    dx = random.uniform(-1200.0, 1200.0)
                else:
                    dy = attack_sign * random.uniform(1200.0, 2600.0)
                    dx = random.uniform(-1500.0, 1500.0)
                yaw = -math.pi / 2 if attack_sign > 0 else math.pi / 2
                _set_car_pose(car, [dx, dy, 17.0], [0, 0, 0], yaw=yaw, boost=random.uniform(45.0, 100.0))

    def _setup_ground_dribble_recovery(self, state: GameState, cars: List[Any], attacker: Any, attack_sign: float, side: float) -> None:
        bx = random.uniform(-1800.0, 1800.0)
        by = attack_sign * random.uniform(-1200.0, 800.0)
        _set_ball(state, [bx, by, random.uniform(100.0, 220.0)], [random.uniform(-250, 250), attack_sign * random.uniform(200, 700), random.uniform(0, 200)])

        drop_recovery = random.random() < 0.4
        az = random.uniform(180.0, 380.0) if drop_recovery else 17.0
        yaw = math.pi / 2 if attack_sign > 0 else -math.pi / 2
        pitch = random.uniform(-0.35, 0.25) if drop_recovery else 0.0
        _set_car_pose(
            attacker,
            [bx - side * random.uniform(150, 450), by - attack_sign * random.uniform(350, 750), az],
            [random.uniform(-200, 200), attack_sign * random.uniform(600, 1300), -150.0 if drop_recovery else 0.0],
            pitch=pitch,
            yaw=yaw + random.uniform(-0.35, 0.35),
            roll=random.uniform(-0.4, 0.4) if drop_recovery else 0.0,
            boost=random.uniform(40.0, 100.0),
        )
        self._place_defenders(cars, attacker, attack_sign, far_space=(random.random() < 0.5))

    def _setup_wall_roll(self, state: GameState, cars: List[Any], attacker: Any, attack_sign: float, side: float) -> None:
        wx = side * (common_values.SIDE_WALL_X - 240.0)
        by = attack_sign * random.uniform(-600.0, 1400.0)
        bz = random.uniform(280.0, 620.0)
        _set_ball(
            state,
            [wx, by, bz],
            [side * 120.0, attack_sign * random.uniform(350.0, 750.0), random.uniform(380.0, 700.0)],
        )
        yaw = math.atan2(attack_sign * 0.8, side * 0.6)
        _set_car_pose(
            attacker,
            [side * (common_values.SIDE_WALL_X - 420.0), by - attack_sign * random.uniform(280.0, 520.0), max(25.0, bz - 220.0)],
            [side * 300.0, attack_sign * random.uniform(550.0, 950.0), 250.0],
            pitch=0.15,
            yaw=yaw,
            boost=random.uniform(75.0, 100.0),
        )
        self._place_defenders(cars, attacker, attack_sign, far_space=(random.random() < 0.75))

    def _setup_wall_under_ball(self, state: GameState, cars: List[Any], attacker: Any, attack_sign: float, side: float) -> None:
        wx = side * (common_values.SIDE_WALL_X - 110.0)
        by = attack_sign * random.uniform(-200.0, 1800.0)
        bz = random.uniform(650.0, 1050.0)
        _set_ball(
            state,
            [wx - side * 40.0, by, bz],
            [-side * random.uniform(60.0, 180.0), attack_sign * random.uniform(250.0, 600.0), random.uniform(250.0, 520.0)],
        )
        roll = -side * (math.pi / 2.0)
        yaw = math.pi / 2.0 if attack_sign > 0 else -math.pi / 2.0
        _set_car_pose(
            attacker,
            [side * (common_values.SIDE_WALL_X - 30.0), by - attack_sign * 160.0, bz - 220.0],
            [0.0, attack_sign * random.uniform(400.0, 800.0), random.uniform(350.0, 650.0)],
            pitch=0.55,
            yaw=yaw,
            roll=roll,
            boost=random.uniform(80.0, 100.0),
        )
        self._place_defenders(cars, attacker, attack_sign, far_space=(random.random() < 0.8))

    def _setup_air_dribble(self, state: GameState, cars: List[Any], attacker: Any, attack_sign: float, side: float) -> None:
        bx = side * random.uniform(400.0, 2200.0)
        by = attack_sign * random.uniform(-400.0, 1800.0)
        bz = random.uniform(750.0, 1250.0)
        bvx = -side * random.uniform(150.0, 450.0)
        bvy = attack_sign * random.uniform(450.0, 850.0)
        bvz = random.uniform(150.0, 420.0)
        _set_ball(state, [bx, by, bz], [bvx, bvy, bvz])

        yaw = math.atan2(bvy, bvx)
        _set_car_pose(
            attacker,
            [bx - bvx * 0.22, by - bvy * 0.22, bz - random.uniform(140.0, 230.0)],
            [bvx * 1.05, bvy * 1.05, bvz + 120.0],
            pitch=0.45,
            yaw=yaw,
            boost=random.uniform(80.0, 100.0),
        )
        self._place_defenders(cars, attacker, attack_sign, far_space=(random.random() < 0.8))

    def _setup_high_aerial_reset(self, state: GameState, cars: List[Any], attacker: Any, attack_sign: float, side: float) -> None:
        bx = side * random.uniform(200.0, 1600.0)
        by = attack_sign * random.uniform(200.0, 2400.0)
        bz = random.uniform(1050.0, 1550.0)
        bvx = -side * random.uniform(80.0, 320.0)
        bvy = attack_sign * random.uniform(350.0, 750.0)
        bvz = random.uniform(80.0, 320.0)
        _set_ball(state, [bx, by, bz], [bvx, bvy, bvz])

        yaw = math.atan2(bvy, bvx)
        inverted = random.random() < 0.5
        _set_car_pose(
            attacker,
            [bx - bvx * 0.25, by - bvy * 0.25, bz - random.uniform(190.0, 310.0)],
            [bvx * 1.05, bvy * 1.05, bvz + 180.0],
            pitch=0.35,
            yaw=yaw,
            roll=math.pi if inverted else 0.0,
            boost=random.uniform(85.0, 100.0),
        )
        self._place_defenders(cars, attacker, attack_sign, far_space=(random.random() < 0.85))


def build_state_mutator(
    cfg: Dict[str, Any],
    progress_file: str | Path | None = None,
    forced_stage: Optional[int] = None,
) -> MutatorSequence:
    env_cfg = cfg.get("environment", {})
    team_size = int(env_cfg.get("team_size", 1))
    spawn_opp = bool(env_cfg.get("spawn_opponents", True))
    blue_size = team_size
    orange_size = team_size if spawn_opp else 0
    return MutatorSequence(
        FixedTeamSizeMutator(blue_size=blue_size, orange_size=orange_size),
        FreestyleCurriculumMutator(cfg, progress_file=progress_file, forced_stage=forced_stage),
    )
