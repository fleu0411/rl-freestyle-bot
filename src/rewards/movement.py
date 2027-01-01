"""Movement mechanics & recovery rewards: wave dash, zap dash, wall dash, chain dash, half flip, fast recovery, speed."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import GameState

from .helpers import is_on_arena_surface, is_on_wall, safe_norm, safe_unit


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
    last_flip_step: int = -999
    flip_speed: float = 0.0
    flip_horiz: float = 0.0
    flip_kind: str = ""
    flip_up: tuple = (0.0, 0.0, 1.0)
    prev_forward: object = None
    prev_up: tuple = (0.0, 0.0, 1.0)
    prev_forward_pitch: float = 0.0
    last_half_flip_step: int = -999
    half_flip_origin: tuple = (0.0, 0.0)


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
                prev_on_ground=is_on_arena_surface(car),
                prev_on_wall=is_on_wall(car),
                prev_speed=speed,
                prev_horiz_speed=h_speed,
                prev_is_flipping=bool(car.is_flipping),
                prev_has_flipped=bool(car.has_flipped),
                prev_z=float(car.physics.position[2]),
                prev_forward_vel=fwd_vel,
                prev_forward=np.array(car.physics.forward, dtype=np.float32),
                prev_forward_pitch=float(car.physics.forward[2]),
                prev_up=tuple(float(x) for x in car.physics.up),
                last_flip_step=0 if car.is_flipping else -999,
                flip_speed=speed,
                flip_horiz=h_speed,
                flip_kind="wall" if is_on_wall(car) else "other",
                flip_up=tuple(float(x) for x in car.physics.up),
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

            surface = is_on_arena_surface(car) or on_wall
            floor = surface and not on_wall and float(pos[2]) < 120.0 and float(up[2]) > 0.55
            just_landed = (not st.prev_on_ground) and surface
            flip_triggered = (car.is_flipping and not st.prev_is_flipping) or (
                car.has_flipped and not st.prev_has_flipped
            )
            dashed_this_step = False

            if car.is_demoed:
                st.last_flip_step = -999

            if not car.is_demoed:
                if flip_triggered:
                    st.flip_kind = "wall" if (st.prev_on_wall or on_wall) else "other"
                    st.flip_up = st.prev_up if st.prev_on_wall else tuple(float(x) for x in up)
                    st.last_flip_step = self.step_count
                    st.flip_speed = st.prev_speed
                    st.flip_horiz = st.prev_horiz_speed

                recent_flip = self.step_count - st.last_flip_step <= max(1, int(round(0.40 / self.step_dt)))
                dash_ready = self.step_count - st.last_dash_step >= max(2, int(round(0.20 / self.step_dt)))
                # A bump, ball collision or being knocked around should not count as a dash.
                clean = int(car.ball_touches or 0) == 0 and car.bump_victim_id is None
                horizontal_dir = safe_unit(np.array([vel[0], vel[1], 0.0], dtype=np.float32))
                forward_aligned = float(np.dot(fwd, horizontal_dir)) > 0.55
                wall_aligned = float(np.dot(fwd, safe_unit(vel))) > 0.65

                # Track landing for zap dash detection (nose-down floor landing)
                if just_landed and floor:
                    st.landing_step = self.step_count
                    st.nose_down_landing = float(fwd[2]) < -0.10 or st.prev_forward_pitch < -0.15
                elif just_landed:
                    st.nose_down_landing = False

                if not (recent_flip and dash_ready and clean):
                    pass
                # 1. Wave Dash: low airborne flip into floor landing with a forward speed burst
                elif (
                    just_landed
                    and floor
                    and st.prev_z < 220.0
                    and float(up[2]) > 0.70
                    and forward_aligned
                    and delta_horiz > 260.0
                    and horiz_speed - st.flip_horiz > 200.0
                ):
                    wave_dash_r = min(1.5, delta_horiz / 500.0)
                    dashed_this_step = True
                    ev["wave_dash"] = 1

                # 2. Zap Dash: new forward flip started right after a nose-down floor landing
                elif (
                    floor
                    and st.nose_down_landing
                    and st.last_flip_step > st.landing_step
                    and 1 <= st.last_flip_step - st.landing_step <= max(2, int(0.40 / self.step_dt))
                    and forward_aligned
                    and delta_horiz > 280.0
                ):
                    zap_dash_r = min(1.5, delta_horiz / 500.0)
                    st.nose_down_landing = False
                    dashed_this_step = True
                    ev["zap_dash"] = 1

                # 3. Wall Dash: flip originating near the same wall and ending attached to it
                elif (
                    on_wall
                    and (st.prev_on_wall or st.flip_kind == "wall")
                    and st.flip_kind == "wall"
                    and wall_aligned
                    and float(np.dot(up, np.asarray(st.flip_up, dtype=np.float32))) > 0.7
                    and delta_speed > 220.0
                    and speed - st.flip_speed > 180.0
                    and speed > 900.0
                ):
                    wall_dash_r = min(1.5, delta_speed / 450.0)
                    dashed_this_step = True
                    ev["wall_dash"] = 1

                # 4. Chain Dash: consecutive distinct dashes within 1.25 seconds
                if dashed_this_step:
                    st.last_flip_step = -999  # one flip can never pay for two dashes
                    dt_since_dash = (self.step_count - st.last_dash_step) * self.step_dt
                    if 0.15 < dt_since_dash <= 1.25:
                        st.dash_chain_count = min(5, st.dash_chain_count + 1)
                        chain_dash_r = float(st.dash_chain_count) * 0.65
                        ev["chain_dash"] = 1
                    else:
                        st.dash_chain_count = 1
                    st.last_dash_step = self.step_count

                # 5. Half Flip: moving backward, backflip, then land facing the previous direction of travel
                torque = getattr(car, "flip_torque", None)
                is_backflip = torque is not None and float(torque[1]) < -0.5
                if st.prev_forward_vel < -350.0 and flip_triggered and is_backflip and st.prev_forward is not None:
                    st.backflip_start_step = self.step_count
                    st.half_flip_origin = (float(st.prev_forward[0]), float(st.prev_forward[1]))
                if st.backflip_start_step > 0:
                    dt_hf = (self.step_count - st.backflip_start_step) * self.step_dt
                    if dt_hf > 1.25:
                        st.backflip_start_step = -999
                    elif floor and float(up[2]) > 0.75 and fwd_vel > 550.0:
                        origin = np.asarray(st.half_flip_origin, dtype=np.float32)
                        turned = float(np.dot(fwd[:2], origin)) < -0.5
                        if turned and self.step_count - st.last_half_flip_step > 15:
                            half_flip_r = 1.0
                            ev["half_flip"] = 1
                            st.last_half_flip_step = self.step_count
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
            if surface:
                st.air_steps = 0
            else:
                st.air_steps += 1
            st.prev_on_ground = surface
            st.prev_forward = np.array(fwd, dtype=np.float32)
            st.prev_forward_pitch = float(fwd[2])
            st.prev_up = tuple(float(x) for x in up)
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
