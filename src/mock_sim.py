"""
Lightweight pure-Python TransitionEngine fallback ONLY for --smoke-test when
RocketSim collision_meshes/ are not present (e.g., headless CI or before mesh dump).
NOT for real training — real training always uses RocketSimEngine with dumped meshes.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from rlgym.api import TransitionEngine
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import GameConfig, GameState, PhysicsObject


class MockRocketSimEngine(TransitionEngine[Any, GameState, np.ndarray]):
    """Simple kinematic physics stub implementing RLGym v2 TransitionEngine."""

    def __init__(self) -> None:
        self._state: GameState | None = None
        self._config = GameConfig()
        self._config.gravity = 1.0
        self._config.boost_consumption = 1.0
        self._config.dodge_deadzone = 0.5

    @property
    def agents(self) -> List[Any]:
        return list(self._state.cars.keys()) if self._state else []

    @property
    def max_num_agents(self) -> int:
        return 6

    @property
    def state(self) -> GameState:
        assert self._state is not None
        return self._state

    @property
    def config(self) -> Dict[str, Any]:
        return {}

    @config.setter
    def config(self, value: Dict[str, Any]) -> None:
        pass

    def create_base_state(self) -> GameState:
        gs = GameState()
        gs.tick_count = 0
        gs.goal_scored = False
        gs.config = self._config
        gs.ball = PhysicsObject()
        gs.ball.position = np.array([0.0, 0.0, 93.15], dtype=np.float32)
        gs.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        gs.ball.angular_velocity = np.zeros(3, dtype=np.float32)
        gs.ball.quaternion = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        gs.boost_pad_timers = np.zeros(len(common_values.BOOST_LOCATIONS), dtype=np.float32)
        gs.cars = {}
        return gs

    def set_state(self, desired_state: GameState, shared_info: Dict[str, Any]) -> GameState:
        self._state = desired_state
        for car in self._state.cars.values():
            car.ball_touches = 0
            car.on_ground = float(car.physics.position[2]) <= 30.0
            car.wheels_with_contact = (car.on_ground,) * 4
            car.demo_respawn_timer = 0.0
            car.bump_victim_id = None
            car.has_jumped = not car.on_ground
            car.has_flipped = False
            car.has_double_jumped = False
            car.is_jumping = False
            car.is_flipping = False
            car.is_holding_jump = False
            car.handbrake = 0.0
            car.air_time_since_jump = 0.0
            car.jump_time = 0.0
            car.flip_time = 0.0
            car.flip_torque = np.zeros(3, dtype=np.float32)
            car.autoflip_timer = 0.0
            car.autoflip_direction = 0.0
            car.boost_active_time = 0.0
            car.supersonic_time = 0.0
        return self._state

    def step(self, actions: Dict[Any, np.ndarray], shared_info: Dict[str, Any]) -> GameState:
        assert self._state is not None
        dt = 1.0 / 120.0
        st = self._state
        st.tick_count += 1
        st.goal_scored = False

        st.ball.linear_velocity[2] -= 650.0 * dt
        st.ball.position = st.ball.position + st.ball.linear_velocity * dt
        if st.ball.position[2] < 93.15:
            st.ball.position[2] = 93.15
            st.ball.linear_velocity[2] = abs(st.ball.linear_velocity[2]) * 0.6
        st.ball.position[0] = np.clip(st.ball.position[0], -common_values.SIDE_WALL_X + 93.0, common_values.SIDE_WALL_X - 93.0)
        st.ball.position[1] = np.clip(st.ball.position[1], -common_values.BACK_WALL_Y + 93.0, common_values.BACK_WALL_Y - 93.0)

        for aid, car in st.cars.items():
            act = np.asarray(actions.get(aid, np.zeros(8)), dtype=np.float32).flatten()
            throttle = float(act[0]) if len(act) > 0 else 0.0
            jump = float(act[5]) > 0.5 if len(act) > 5 else False
            boost = float(act[6]) > 0.5 if len(act) > 6 else False

            accel = car.physics.forward * (throttle * 1600.0 + (991.0 if boost and car.boost_amount > 0 else 0.0))
            car.physics.linear_velocity = car.physics.linear_velocity + accel * dt
            if jump and car.on_ground:
                car.physics.linear_velocity[2] += 300.0
                car.on_ground = False
                car.has_jumped = True
            if not car.on_ground:
                car.physics.linear_velocity[2] -= 650.0 * dt
            car.physics.position = car.physics.position + car.physics.linear_velocity * dt
            if car.physics.position[2] <= 17.0:
                car.physics.position[2] = 17.0
                car.physics.linear_velocity[2] = 0.0
                car.on_ground = True
                car.has_jumped = False
                car.has_flipped = False
            car.physics.position[0] = np.clip(car.physics.position[0], -common_values.SIDE_WALL_X + 50.0, common_values.SIDE_WALL_X - 50.0)
            car.physics.position[1] = np.clip(car.physics.position[1], -common_values.BACK_WALL_Y + 50.0, common_values.BACK_WALL_Y - 50.0)
            car.wheels_with_contact = (car.on_ground,) * 4
            car.boost_active_time = dt if (boost and car.boost_amount > 0) else 0.0
            if car.is_boosting:
                car.boost_amount = max(0.0, car.boost_amount - 33.3 * dt)
            car.supersonic_time = dt if float(np.linalg.norm(car.physics.linear_velocity)) >= 2200.0 else 0.0

            dist = float(np.linalg.norm(car.physics.position - st.ball.position))
            if dist < 170.0:
                car.ball_touches = 1
                push = (st.ball.position - car.physics.position) / max(dist, 1e-3)
                st.ball.linear_velocity = st.ball.linear_velocity + push * 450.0
            else:
                car.ball_touches = 0

        return st

    def close(self) -> None:
        pass
