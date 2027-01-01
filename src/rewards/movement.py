"""Movement mechanics & recovery rewards: wave dash, zap dash, wall dash, chain dash, half flip, fast recovery, speed."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import GameState

from .helpers import is_on_wall, safe_norm, safe_unit


@dataclass
class _CarMoveState:
    prev_on_ground: bool = True
    prev_on_wall: bool = False
    prev_speed: float = 0.0
    prev_horiz_speed: float = 0.0
    prev_is_flipping: bool = False
    prev_has_flipped: bool = False
    prev_z: float = 17.0
    prev_forward_vel: float = 0.0
    prev_wheels_contact: int = 4
    air_steps: int = 0
    last_dash_step: int = -999
    dash_chain_count: int = 0
    landing_step: int = -999
    nose_down_landing: bool = False
    backflip_start_step: int = -999


class MovementRewards:
    """Tracks movement mechanics and fast recoveries for every car."""

    def __init__(self, step_dt: float = 8.0 / 120.0) -> None:
        self.step_dt = step_dt
        self.step_count = 0
        self.cars: Dict[Any, _CarMoveState] = {}

    def reset(self, state: GameState) -> None:
        self.step_count = 0
        self.cars = {}
        for aid, car in state.cars.items():
            vel = car.physics.linear_velocity
            speed = safe_norm(vel)
            h_speed = float(np.linalg.norm(vel[:2]))
            fwd_vel = float(np.dot(vel, car.physics.forward))
            self.cars[aid] = _CarMoveState(
                prev_on_ground=bool(car.on_ground),
                prev_on_wall=is_on_wall(car),
                prev_speed=speed,
                prev_horiz_speed=h_speed,
                prev_is_flipping=bool(car.is_flipping),
                prev_has_flipped=bool(car.has_flipped),
                prev_z=float(car.physics.position[2]),
                prev_forward_vel=fwd_vel,
                prev_wheels_contact=int(sum(car.wheels_with_contact)) if hasattr(car, "wheels_with_contact") else (4 if car.on_ground else 0),
            )

    def compute(self, state: GameState) -> Tuple_Out:
        self.step_count += 1
        out: Dict[Any, Dict[str, float]] = {}
        events: Dict[Any, Dict[str, int]] = {}

        for aid, car in state.cars.items():
            st = self.cars.setdefault(aid, _CarMoveState())
            vel = car.physics.linear_velocity
            pos = car.physics.position
            fwd = car.physics.forward
            up = car.physics.up

            speed = safe_norm(vel)
            horiz_speed = float(np.linalg.norm(vel[:2]))
            delta_speed = speed - st.prev_speed
            delta_horiz = horiz_speed - st.prev_horiz_speed
            fwd_vel = float(np.dot(vel, fwd))
            on_wall = is_on_wall(car)
            wheels_contact = (
                int(sum(car.wheels_with_contact))
                if hasattr(car, "wheels_with_contact")
                else (4 if car.on_ground else 0)
            )

            wave_dash_r = 0.0
            zap_dash_r = 0.0
            wall_dash_r = 0.0
            chain_dash_r = 0.0
            half_flip_r = 0.0
            fast_recovery_r = 0.0
            supersonic_r = 0.0
            ev = {"wave_dash": 0, "zap_dash": 0, "wall_dash": 0, "chain_dash": 0, "half_flip": 0}

            just_landed = (not st.prev_on_ground) and bool(car.on_ground)
            flip_triggered = (car.is_flipping and not st.prev_is_flipping) or (
                car.has_flipped and not st.prev_has_flipped
            )
            dashed_this_step = False

            if not car.is_demoed:
                # Track landing for zap dash detection (front-wheels / nose-down landing)
                if just_landed and not on_wall:
                    st.landing_step = self.step_count
                    st.nose_down_landing = (float(fwd[2]) < -0.10) or (0 < st.prev_wheels_contact < 4)

                # 1. Wave Dash: low airborne flip into floor landing with immediate horizontal burst
                if (
                    just_landed
                    and not on_wall
                    and float(up[2]) > 0.70
                    and (car.is_flipping or st.prev_is_flipping or flip_triggered)
                    and delta_horiz > 260.0
                ):
                    wave_dash_r = min(1.5, delta_horiz / 500.0)
                    dashed_this_step = True
                    ev["wave_dash"] = 1

                # 2. Zap Dash: quick ground flip/dash right after a nose-down / partial-wheel landing
                steps_since_land = self.step_count - st.landing_step
                if (
                    car.on_ground
                    and not on_wall
                    and st.nose_down_landing
                    and 1 <= steps_since_land <= max(2, int(0.40 / self.step_dt))
                    and (flip_triggered or car.is_flipping)
                    and delta_horiz > 280.0
                ):
                    zap_dash_r = min(1.5, delta_horiz / 500.0)
                    st.nose_down_landing = False
                    dashed_this_step = True
                    ev["zap_dash"] = 1

                # 3. Wall Dash: rapid flip/dash while staying on a wall with speed burst
                if (
                    (on_wall or st.prev_on_wall)
                    and car.on_ground
                    and (flip_triggered or car.is_flipping or st.prev_is_flipping)
                    and delta_speed > 220.0
                    and speed > 900.0
                ):
                    wall_dash_r = min(1.5, delta_speed / 450.0)
                    dashed_this_step = True
                    ev["wall_dash"] = 1

                # 4. Chain Dash: consecutive wave/zap/wall dashes within 1.2 seconds
                if dashed_this_step:
                    dt_since_dash = (self.step_count - st.last_dash_step) * self.step_dt
                    if 0.05 < dt_since_dash <= 1.25:
                        st.dash_chain_count = min(5, st.dash_chain_count + 1)
                        chain_dash_r = float(st.dash_chain_count) * 0.65
                        ev["chain_dash"] = 1
                    else:
                        st.dash_chain_count = 1
                    st.last_dash_step = self.step_count

                # 5. Half Flip: backward velocity -> flip -> facing forward & landed cleanly within ~1.1s
                if st.prev_forward_vel < -350.0 and flip_triggered:
                    st.backflip_start_step = self.step_count
                if st.backflip_start_step > 0:
                    dt_hf = (self.step_count - st.backflip_start_step) * self.step_dt
                    if dt_hf > 1.25:
                        st.backflip_start_step = -999
                    elif car.on_ground and float(up[2]) > 0.75 and fwd_vel > 550.0:
                        half_flip_r = 1.0
                        ev["half_flip"] = 1
                        st.backflip_start_step = -999

                # 6. Fast Recovery: landing wheels-down aligned with velocity after air time
                if just_landed and st.air_steps >= 4:
                    vel_dir = safe_unit(vel)
                    align = float(np.dot(fwd, vel_dir))
                    if align > 0.65 and speed > 650.0:
                        fast_recovery_r = align * min(1.0, speed / common_values.CAR_MAX_SPEED)
                    elif align < 0.1 and speed > 500.0:
                        # Small nudge against awkward sideways/backward flops
                        fast_recovery_r = -0.25

                # 7. Supersonic / high speed aligned toward play
                if speed > 1300.0:
                    to_ball = safe_unit(state.ball.position - pos)
                    play_align = max(0.0, float(np.dot(safe_unit(vel), to_ball)))
                    speed_frac = (speed - 1300.0) / (common_values.CAR_MAX_SPEED - 1300.0)
                    supersonic_r = float(np.clip(speed_frac, 0.0, 1.0)) * (0.35 + 0.65 * play_align)

            # Update per-car movement state
            if car.on_ground:
                st.air_steps = 0
            else:
                st.air_steps += 1
            st.prev_on_ground = bool(car.on_ground)
            st.prev_on_wall = on_wall
            st.prev_speed = speed
            st.prev_horiz_speed = horiz_speed
            st.prev_is_flipping = bool(car.is_flipping)
            st.prev_has_flipped = bool(car.has_flipped)
            st.prev_z = float(pos[2])
            st.prev_forward_vel = fwd_vel
            st.prev_wheels_contact = wheels_contact

            out[aid] = {
                "wave_dash": wave_dash_r,
                "zap_dash": zap_dash_r,
                "wall_dash": wall_dash_r,
                "chain_dash": chain_dash_r,
                "half_flip": half_flip_r,
                "fast_recovery": fast_recovery_r,
                "supersonic_speed": supersonic_r,
            }
            events[aid] = ev

        return out, events


Tuple_Out = tuple[Dict[Any, Dict[str, float]], Dict[Any, Dict[str, int]]]
