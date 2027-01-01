"""Freestyle mechanics rewards: wall takeoffs, air touches, air dribbles, flip resets, multi-resets, flip-after-reset, mustys, maktufs, arsenal resets, freestyle goals."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import GameState

from .helpers import attack_goal_pos, is_near_wall, is_on_arena_surface, is_on_wall, safe_norm, safe_unit


@dataclass
class _CarFreestyleState:
    prev_on_ground: bool = True
    prev_on_wall: bool = False
    prev_has_flip: bool = True
    prev_is_flipping: bool = False
    prev_air_steps: int = 0
    wall_pop_step: int = -999
    wall_takeoff_paid: bool = False
    last_air_touch_step: int = -999
    air_dribble_steps: int = 0
    possession_resets: int = 0
    last_reset_step: int = -999
    pending_reset_flip_use: bool = False
    last_freestyle_step: int = -999
    last_freestyle_resets: int = 0
    last_musty_step: int = -999


class FreestyleRewards:
    """
    Stateful detector for Rocket League freestyle mechanics.
    Every freestyle reward is later modulated by Space Awareness so the bot
    goes for clips when it has time & space and plays safe under pressure.
    """

    def __init__(self, step_dt: float = 8.0 / 120.0) -> None:
        self.step_dt = step_dt
        self.step_count = 0
        self.prev_ball_vel = np.zeros(3, dtype=np.float32)
        self.cars: Dict[Any, _CarFreestyleState] = {}

    def reset(self, state: GameState) -> None:
        self.step_count = 0
        self.prev_ball_vel = np.array(state.ball.linear_velocity, dtype=np.float32)
        self.cars = {}
        for aid, car in state.cars.items():
            self.cars[aid] = _CarFreestyleState(
                prev_on_ground=bool(car.on_ground),
                prev_on_wall=is_on_wall(car),
                prev_has_flip=bool(car.has_flip or car.can_flip),
                prev_is_flipping=bool(car.is_flipping),
            )

    def compute(
        self,
        state: GameState,
        freestyle_mults: Dict[Any, float],
    ) -> Tuple[Dict[Any, Dict[str, float]], Dict[Any, Dict[str, int]]]:
        self.step_count += 1
        ball_pos = state.ball.position
        ball_vel = state.ball.linear_velocity
        delta_ball_vel = safe_norm(ball_vel - self.prev_ball_vel)

        out: Dict[Any, Dict[str, float]] = {}
        events: Dict[Any, Dict[str, int]] = {}

        for aid, car in state.cars.items():
            st = self.cars.setdefault(aid, _CarFreestyleState())
            pos = car.physics.position
            vel = car.physics.linear_velocity
            fwd = car.physics.forward
            up = car.physics.up
            att_goal = attack_goal_pos(car)
            fs_mult = freestyle_mults.get(aid, 1.0)

            car_to_ball = ball_pos - pos
            dist_to_ball = safe_norm(car_to_ball)
            to_goal = safe_unit(att_goal - ball_pos)
            ball_vel_to_goal = float(np.dot(ball_vel, to_goal)) / common_values.BALL_MAX_SPEED

            on_wall = is_on_wall(car)
            on_surface = is_on_arena_surface(car)
            airborne = not on_surface
            has_flip_now = bool(car.has_flip or car.can_flip)
            wheels_contact = (
                int(sum(car.wheels_with_contact))
                if hasattr(car, "wheels_with_contact")
                else 0
            )

            wall_takeoff_r = 0.0
            air_touch_r = 0.0
            air_dribble_r = 0.0
            flip_reset_r = 0.0
            multi_reset_r = 0.0
            flip_after_reset_r = 0.0
            musty_r = 0.0
            maktuf_r = 0.0
            arsenal_r = 0.0
            freestyle_goal_r = 0.0

            ev = {
                "wall_takeoff": 0,
                "flip_reset": 0,
                "multi_reset": 0,
                "musty": 0,
                "maktuf": 0,
                "arsenal": 0,
                "freestyle_goal": 0,
            }

            if on_surface:
                # Reset airborne play counters when back on ground
                st.air_dribble_steps = 0
                st.possession_resets = 0
                st.pending_reset_flip_use = False
                st.prev_air_steps = 0
            else:
                st.prev_air_steps += 1

            if not car.is_demoed:
                # ----------------------------------------------------------
                # 1. Wall Takeoff: pop ball off wall, jump off wall closely behind it
                # ----------------------------------------------------------
                if (on_wall or is_near_wall(pos, 450.0)) and car.ball_touches > 0 and float(ball_pos[2]) > 260.0:
                    if float(ball_vel[2]) > 150.0:
                        st.wall_pop_step = self.step_count
                        st.wall_takeoff_paid = False

                if (
                    not st.wall_takeoff_paid
                    and airborne
                    and (self.step_count - st.wall_pop_step) * self.step_dt <= 1.1
                    and float(pos[2]) > 350.0
                    and float(ball_pos[2]) > 400.0
                    and dist_to_ball < 650.0
                    and float(vel[2]) > 100.0
                ):
                    wall_takeoff_r = 1.0 * fs_mult
                    st.wall_takeoff_paid = True
                    st.last_freestyle_step = self.step_count
                    ev["wall_takeoff"] = 1

                # ----------------------------------------------------------
                # 2. Air Touch (controlled airborne ball contact, cooldown=5 steps)
                # ----------------------------------------------------------
                if (
                    airborne
                    and car.ball_touches > 0
                    and float(pos[2]) > 220.0
                    and float(ball_pos[2]) > 260.0
                    and (self.step_count - st.last_air_touch_step) >= 5
                ):
                    height_bonus = min(1.0, float(ball_pos[2]) / 1200.0)
                    goal_bonus = max(0.0, ball_vel_to_goal)
                    air_touch_r = (0.45 + 0.35 * height_bonus + 0.40 * goal_bonus) * fs_mult
                    st.last_air_touch_step = self.step_count
                    st.last_freestyle_step = self.step_count

                # ----------------------------------------------------------
                # 3. Sustained Air Dribble (close airborne control moving toward net)
                # ----------------------------------------------------------
                if (
                    airborne
                    and float(pos[2]) > 250.0
                    and float(ball_pos[2]) > 280.0
                    and dist_to_ball < 360.0
                    and float(pos[2]) <= float(ball_pos[2]) + 75.0
                    and (ball_vel_to_goal > 0.05 or float(ball_vel[2]) > 50.0)
                ):
                    st.air_dribble_steps = min(45, st.air_dribble_steps + 1)
                    # Smooth ramp so sustained carries beat single lucky brushes
                    carry_scale = min(1.0, st.air_dribble_steps / 12.0)
                    proximity = 1.0 - (dist_to_ball / 360.0)
                    air_dribble_r = (0.4 + 0.6 * carry_scale) * (0.5 + 0.5 * proximity) * fs_mult
                    if st.air_dribble_steps >= 6:
                        st.last_freestyle_step = self.step_count
                else:
                    st.air_dribble_steps = max(0, st.air_dribble_steps - 2)

                # ----------------------------------------------------------
                # 4. Flip Reset + Multi-Reset + Maktuf + Arsenal Detection
                # ----------------------------------------------------------
                # True Rocket League flip reset: airborne car gets all 4 wheels on ball
                # and regains its flip (has_flip transitions False -> True while airborne,
                # OR wheels_with_contact == 4 on ball while airborne after jump timer).
                regained_flip = (not st.prev_has_flip) and has_flip_now
                four_wheel_ball_hit = (
                    wheels_contact >= 4
                    and dist_to_ball < 240.0
                    and st.prev_air_steps >= 3
                    and (self.step_count - st.last_reset_step) >= 8
                )
                is_flip_reset = (
                    airborne
                    and float(pos[2]) > 220.0
                    and float(ball_pos[2]) > 250.0
                    and dist_to_ball < 260.0
                    and (regained_flip or (four_wheel_ball_hit and has_flip_now))
                    and (self.step_count - st.last_reset_step) >= 8
                )

                if is_flip_reset:
                    st.possession_resets = min(5, st.possession_resets + 1)
                    st.last_reset_step = self.step_count
                    st.pending_reset_flip_use = True
                    st.last_freestyle_step = self.step_count
                    st.last_freestyle_resets = max(st.last_freestyle_resets, st.possession_resets)

                    flip_reset_r = 1.0 * fs_mult
                    ev["flip_reset"] = 1

                    if st.possession_resets >= 2:
                        # Escalating multi-reset reward (2x, 3x, 4x, 5x)
                        multi_reset_r = float(st.possession_resets - 1) * fs_mult
                        ev["multi_reset"] = 1

                    # Maktuf-style reset: inverted/side-rolled underside scoop with strong upward lift
                    if float(up[2]) < -0.35 and float(ball_vel[2]) > 220.0:
                        maktuf_r = 1.0 * fs_mult
                        ev["maktuf"] = 1

                    # Arsenal-style reset: nose pitched downward under the ball popping it upward
                    if float(fwd[2]) < -0.35 and float(pos[2]) < float(ball_pos[2]) + 30.0:
                        arsenal_r = 1.0 * fs_mult
                        ev["arsenal"] = 1

                # ----------------------------------------------------------
                # 5. Flip-After-Reset Usage (prevents useless resets with no follow-up)
                # ----------------------------------------------------------
                if st.pending_reset_flip_use:
                    dt_reset = (self.step_count - st.last_reset_step) * self.step_dt
                    if dt_reset > 2.2:
                        st.pending_reset_flip_use = False
                    elif (car.is_flipping or car.has_flipped) and car.ball_touches > 0 and delta_ball_vel > 220.0:
                        power = min(1.5, delta_ball_vel / 800.0)
                        goal_align = max(0.2, 0.5 + 0.5 * ball_vel_to_goal)
                        flip_after_reset_r = power * goal_align * fs_mult
                        st.pending_reset_flip_use = False
                        st.last_freestyle_step = self.step_count

                # ----------------------------------------------------------
                # 6. Musty Flick Detection
                # Backflip scoop touch from below/behind the ball with strong forward/upward pop
                # ----------------------------------------------------------
                if (
                    airborne
                    and car.is_flipping
                    and car.ball_touches > 0
                    and (self.step_count - st.last_musty_step) >= 12
                    and float(pos[2]) <= float(ball_pos[2]) + 40.0
                    and delta_ball_vel > 380.0
                    and ball_vel_to_goal > 0.15
                ):
                    # Car is tilted past vertical / inverted or pitching back during scoop
                    backflip_posture = (float(up[2]) < 0.25) or (float(fwd[2]) < -0.25)
                    # Check flip_torque pitch sign if available (negative/backward pitch)
                    flip_torque = getattr(car, "flip_torque", None)
                    has_pitch_torque = (
                        flip_torque is not None and abs(float(flip_torque[1])) > 0.2
                    )
                    if backflip_posture or has_pitch_torque:
                        musty_r = min(1.5, delta_ball_vel / 900.0) * fs_mult
                        st.last_musty_step = self.step_count
                        st.last_freestyle_step = self.step_count
                        ev["musty"] = 1

                # ----------------------------------------------------------
                # 7. Freestyle Goal Bonus (scoring within 4.5s of a freestyle play)
                # ----------------------------------------------------------
                if state.goal_scored and state.scoring_team == car.team_num:
                    dt_fs = (self.step_count - st.last_freestyle_step) * self.step_dt
                    if dt_fs <= 4.5:
                        bonus_scale = 1.0 + 0.5 * min(3, st.last_freestyle_resets)
                        freestyle_goal_r = bonus_scale
                        ev["freestyle_goal"] = 1

            # Update per-car history
            st.prev_on_ground = bool(car.on_ground)
            st.prev_on_wall = on_wall
            st.prev_has_flip = has_flip_now
            st.prev_is_flipping = bool(car.is_flipping)

            out[aid] = {
                "wall_takeoff": wall_takeoff_r,
                "air_touch": air_touch_r,
                "air_dribble": air_dribble_r,
                "flip_reset": flip_reset_r,
                "multi_reset_bonus": multi_reset_r,
                "flip_after_reset": flip_after_reset_r,
                "musty_flick": musty_r,
                "maktuf_reset": maktuf_r,
                "arsenal_reset": arsenal_r,
                "freestyle_goal_bonus": freestyle_goal_r,
            }
            events[aid] = ev

        self.prev_ball_vel = np.array(ball_vel, dtype=np.float32)
        return out, events
