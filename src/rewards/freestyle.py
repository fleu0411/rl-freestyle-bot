"""Freestyle mechanics rewards: wall takeoffs, air touches, air dribbles, flip resets, multi-resets, flip-after-reset, mustys, maktufs, arsenal resets, freestyle goals."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import numpy as np
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import GameState

from .helpers import attack_goal_pos, is_on_arena_surface, is_on_wall, safe_norm, safe_unit
from .wall import WallTakeoffDetector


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
    last_own_touch_step: int = -999
    prev_touch: bool = False
    last_air_contact_step: int = -999
    dribble_paid_steps: int = 0
    dribble_control_steps: int = 0
    # Combo tracking for the current airborne possession.
    combo_touch_step: int = -999
    combo_dribble_steps: int = 0
    combo_sustained_step: int = -999
    combo_takeoff_step: int = -999
    combo_chain_touched: bool = False
    combo_chain_dribble_steps: int = 0
    combo_chain_ready: bool = False
    paid_combos: set = field(default_factory=set)
    last_combo_steps: dict = field(default_factory=dict)


class FreestyleRewards:
    """
    Stateful detector for Rocket League freestyle mechanics.
    Every freestyle reward is later modulated by Space Awareness so the bot
    goes for clips when it has time & space and plays safe under pressure.
    """

    def __init__(self, step_dt: float = 8.0 / 120.0, wall_cfg=None) -> None:
        self.step_dt = step_dt
        self.wall = WallTakeoffDetector(step_dt, wall_cfg)
        self.step_count = 0
        self.prev_ball_vel = np.zeros(3, dtype=np.float32)
        self.cars: Dict[Any, _CarFreestyleState] = {}

    def reset(self, state: GameState) -> None:
        self.wall.reset(state)
        self.step_count = 0
        self.prev_ball_vel = np.array(state.ball.linear_velocity, dtype=np.float32)
        self.cars = {}
        for aid, car in state.cars.items():
            self.cars[aid] = _CarFreestyleState(
                prev_on_ground=is_on_arena_surface(car),
                prev_on_wall=is_on_wall(car),
                prev_has_flip=bool(car.has_flip or car.can_flip),
                prev_is_flipping=bool(car.is_flipping),
            )

    @staticmethod
    def _clear_combo_possession(st: _CarFreestyleState) -> None:
        st.combo_touch_step = -999
        st.combo_dribble_steps = 0
        st.combo_sustained_step = -999
        st.combo_takeoff_step = -999
        st.combo_chain_touched = False
        st.combo_chain_dribble_steps = 0
        st.combo_chain_ready = False
        st.paid_combos = set()

    def compute(
        self,
        state: GameState,
        freestyle_mults: Dict[Any, float],
    ) -> Tuple[Dict[Any, Dict[str, float]], Dict[Any, Dict[str, int]]]:
        self.step_count += 1
        wall_terms, wall_events = self.wall.compute(state, freestyle_mults)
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
            combo_r = {
                "combo_dribble_reset": 0.0,
                "combo_takeoff_dribble": 0.0,
                "combo_takeoff_chain": 0.0,
            }
            is_dribbling = False
            is_flip_reset = False

            ev = {
                "air_touch": 0,
                "wall_takeoff": 0,
                "flip_reset": 0,
                "multi_reset": 0,
                "musty": 0,
                "maktuf": 0,
                "arsenal": 0,
                "freestyle_goal": 0,
                "combo_dribble_reset": 0,
                "combo_takeoff_dribble": 0,
                "combo_takeoff_chain": 0,
            }

            if on_surface:
                # Reset airborne play counters when back on ground
                st.air_dribble_steps = 0
                st.dribble_paid_steps = 0
                st.last_own_touch_step = -999
                st.possession_resets = 0
                st.pending_reset_flip_use = False
                st.prev_air_steps = 0
            else:
                st.prev_air_steps += 1

            if not car.is_demoed:
                # ----------------------------------------------------------
                # 1. Wall Takeoff: strict sequence, counted once per takeoff
                # ----------------------------------------------------------
                wall_r = wall_terms[aid]
                ev.update(wall_events[aid])
                if ev["wall_takeoff"] or ev["wall_takeoff_air_touch"]:
                    st.last_freestyle_step = self.step_count

                opponent_touch = any(
                    int(o.ball_touches or 0) > 0
                    for oid, o in state.cars.items()
                    if oid != aid and o.team_num != car.team_num
                )
                touched = int(car.ball_touches or 0) > 0 and dist_to_ball < 280.0
                if touched and airborne:
                    st.last_own_touch_step = self.step_count
                elif opponent_touch:
                    st.last_own_touch_step = -999

                # ----------------------------------------------------------
                # 2. Air Touch: a distinct contact after sustained flight
                # ----------------------------------------------------------
                if (
                    airborne
                    and touched
                    and not opponent_touch
                    and st.prev_air_steps >= 3
                    and not st.prev_touch
                    and float(pos[2]) > 220.0
                    and float(ball_pos[2]) > 260.0
                    and float(np.linalg.norm(ball_vel - vel)) < 1800.0
                    and (self.step_count - st.last_air_touch_step) >= 5
                ):
                    height_bonus = min(1.0, float(ball_pos[2]) / 1200.0)
                    goal_bonus = max(0.0, ball_vel_to_goal)
                    air_touch_r = (0.45 + 0.35 * height_bonus + 0.40 * goal_bonus) * fs_mult
                    st.last_air_touch_step = self.step_count
                    st.last_freestyle_step = self.step_count
                    ev["air_touch"] = 1

                # ----------------------------------------------------------
                # 3. Sustained Air Dribble (requires own recent airborne touch)
                # ----------------------------------------------------------
                if (
                    airborne
                    and (self.step_count - st.last_own_touch_step) * self.step_dt <= 1.2
                    and float(pos[2]) > 250.0
                    and float(ball_pos[2]) > 280.0
                    and dist_to_ball < 360.0
                    and float(pos[2]) <= float(ball_pos[2]) + 75.0
                    and safe_norm(ball_vel - vel) < 900.0
                    and (ball_vel_to_goal > 0.05 or float(ball_vel[2]) > 50.0)
                ):
                    st.air_dribble_steps = min(45, st.air_dribble_steps + 1)
                    # Smooth ramp so sustained carries beat single lucky brushes
                    carry_scale = min(1.0, st.air_dribble_steps / 12.0)
                    proximity = 1.0 - (dist_to_ball / 360.0)
                    if st.dribble_paid_steps < 45:
                        air_dribble_r = (0.4 + 0.6 * carry_scale) * (0.5 + 0.5 * proximity) * fs_mult
                        st.dribble_paid_steps += 1
                    if st.air_dribble_steps >= 6:
                        st.last_freestyle_step = self.step_count
                    is_dribbling = True
                else:
                    st.air_dribble_steps = max(0, st.air_dribble_steps - 2)

                # ----------------------------------------------------------
                # 4. Flip Reset + Multi-Reset + Maktuf + Arsenal Detection
                # ----------------------------------------------------------
                # A real reset restores a previously unavailable flip through the
                # car's own contact with the ball. Proximity or wheel flags alone
                # are not enough.
                regained_flip = (not st.prev_has_flip) and has_flip_now
                is_flip_reset = (
                    airborne
                    and not st.prev_on_ground
                    and float(pos[2]) > 220.0
                    and float(ball_pos[2]) > 250.0
                    and touched
                    and not opponent_touch
                    and dist_to_ball < 240.0
                    and regained_flip
                    and not car.has_jumped
                    and not car.is_flipping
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

                    # Named reset styles require the reset contact itself to lift the ball.
                    lift = float(ball_vel[2]) - float(self.prev_ball_vel[2])
                    under_ball = float(ball_pos[2]) - float(pos[2])
                    # Maktuf-style: upside down beneath the ball, scooping it up.
                    if (
                        float(up[2]) < -0.60
                        and under_ball > 60.0
                        and float(ball_vel[2]) > 220.0
                        and lift > 120.0
                    ):
                        maktuf_r = 1.0 * fs_mult
                        ev["maktuf"] = 1
                    # Arsenal-style: nose distinctly downward, car below the ball.
                    elif (
                        float(fwd[2]) < -0.60
                        and under_ball > 60.0
                        and float(ball_vel[2]) > 200.0
                        and lift > 120.0
                    ):
                        arsenal_r = 1.0 * fs_mult
                        ev["arsenal"] = 1

                # ----------------------------------------------------------
                # 5. Flip-After-Reset Usage (prevents useless resets with no follow-up)
                # ----------------------------------------------------------
                if st.pending_reset_flip_use:
                    dt_reset = (self.step_count - st.last_reset_step) * self.step_dt
                    if dt_reset > 2.2:
                        st.pending_reset_flip_use = False
                    elif airborne and car.is_flipping and touched and not opponent_touch and delta_ball_vel > 220.0:
                        power = min(1.5, delta_ball_vel / 800.0)
                        goal_align = max(0.2, 0.5 + 0.5 * ball_vel_to_goal)
                        flip_after_reset_r = power * goal_align * fs_mult
                        st.pending_reset_flip_use = False
                        st.last_freestyle_step = self.step_count

                # ----------------------------------------------------------
                # 6. Musty Flick: actual backflip, hitting from below and behind
                # ----------------------------------------------------------
                flip_torque = getattr(car, "flip_torque", None)
                # RocketSim: flipRelTorque.y > 0 is a forward dodge, < 0 a backward dodge.
                backflip = (
                    flip_torque is not None
                    and float(flip_torque[1]) < -0.5
                    and abs(float(flip_torque[1])) > abs(float(flip_torque[0]))
                )
                goal_gain = float(np.dot(ball_vel - self.prev_ball_vel, to_goal))
                behind_ball = float(np.dot(car_to_ball[:2], safe_unit(att_goal - pos)[:2])) > 30.0
                tilted = float(up[2]) < 0.25 or float(fwd[2]) < -0.25
                if (
                    airborne
                    and car.is_flipping
                    and backflip
                    and tilted
                    and touched
                    and not opponent_touch
                    and (self.step_count - st.last_musty_step) >= 15
                    and float(ball_pos[2]) - float(pos[2]) >= 35.0
                    and float(ball_pos[2]) > 140.0
                    and behind_ball
                    and delta_ball_vel > 380.0
                    and goal_gain > 300.0
                    and float(ball_vel[2]) > -50.0
                    and ball_vel_to_goal > 0.15
                ):
                    musty_r = min(1.5, delta_ball_vel / 900.0) * fs_mult
                    st.last_musty_step = self.step_count
                    st.last_freestyle_step = self.step_count
                    ev["musty"] = 1

                # ----------------------------------------------------------
                # Combos: each pays once per airborne possession
                # ----------------------------------------------------------
                now = self.step_count
                if on_surface or opponent_touch:
                    self._clear_combo_possession(st)
                else:
                    own_touch = touched and airborne

                    def pay_combo(name: str) -> bool:
                        if name in st.paid_combos:
                            return False
                        last = st.last_combo_steps.get(name, -999)
                        if (now - last) * self.step_dt + 1e-6 < 3.0:
                            return False
                        st.paid_combos.add(name)
                        st.last_combo_steps[name] = now
                        combo_r[name] = float(fs_mult)
                        ev[name] = 1
                        return True

                    # A dribble counts only after an earlier airborne touch by this car.
                    had_own_touch = (
                        st.combo_touch_step >= 0
                        and (now - st.combo_touch_step) * self.step_dt <= 1.2
                    )
                    if is_dribbling and had_own_touch:
                        if not is_flip_reset:
                            st.combo_dribble_steps = min(45, st.combo_dribble_steps + 1)
                    elif not is_dribbling:
                        st.combo_dribble_steps = max(0, st.combo_dribble_steps - 2)

                    if (
                        is_dribbling and had_own_touch
                        and st.combo_dribble_steps >= 6
                        and st.air_dribble_steps >= 6
                    ):
                        st.combo_sustained_step = now

                    if ev["wall_takeoff"] and airborne:
                        st.combo_takeoff_step = now
                        st.combo_chain_touched = False
                        st.combo_chain_dribble_steps = 0
                        st.combo_chain_ready = False

                    if st.combo_takeoff_step >= 0:
                        if (now - st.combo_takeoff_step) * self.step_dt > 5.0:
                            st.combo_takeoff_step = -999
                            st.combo_chain_touched = False
                            st.combo_chain_dribble_steps = 0
                            st.combo_chain_ready = False
                        elif now > st.combo_takeoff_step:
                            if is_dribbling and st.combo_chain_touched and not is_flip_reset:
                                st.combo_chain_dribble_steps += 1
                            elif not is_dribbling:
                                st.combo_chain_dribble_steps = 0
                            if st.combo_chain_dribble_steps >= 6 and not st.combo_chain_ready:
                                st.combo_chain_ready = True
                                pay_combo("combo_takeoff_dribble")
                            if own_touch and not is_flip_reset:
                                st.combo_chain_touched = True

                    if is_flip_reset and own_touch and had_own_touch:
                        if (
                            st.combo_sustained_step >= 0
                            and (now - st.combo_sustained_step) * self.step_dt <= 1.0 + 1e-6
                        ):
                            pay_combo("combo_dribble_reset")
                        if (
                            st.combo_takeoff_step >= 0
                            and st.combo_chain_ready
                            and st.combo_chain_touched
                            and now > st.combo_takeoff_step
                        ):
                            pay_combo("combo_takeoff_chain")
                        # Another combo needs a new dribble after this reset.
                        st.combo_sustained_step = -999
                        st.combo_dribble_steps = 0
                        st.combo_chain_ready = False
                        st.combo_chain_dribble_steps = 0
                        st.combo_takeoff_step = -999

                    if own_touch:
                        st.combo_touch_step = now

                # ----------------------------------------------------------
                # 7. Freestyle Goal Bonus (scoring within 4.5s of a freestyle play)
                # ----------------------------------------------------------
                if state.goal_scored and state.scoring_team == car.team_num:
                    dt_fs = (self.step_count - st.last_freestyle_step) * self.step_dt
                    if dt_fs <= 4.5:
                        bonus_scale = 1.0 + 0.5 * min(3, st.last_freestyle_resets)
                        freestyle_goal_r = bonus_scale
                        ev["freestyle_goal"] = 1

            if car.is_demoed or state.goal_scored:
                self._clear_combo_possession(st)

            # Update per-car history
            st.prev_on_ground = bool(on_surface)
            st.prev_touch = int(car.ball_touches or 0) > 0
            st.prev_on_wall = on_wall
            st.prev_has_flip = has_flip_now
            st.prev_is_flipping = bool(car.is_flipping)

            out[aid] = {
                "wall_takeoff": wall_terms[aid]["wall_takeoff"],
                "wall_takeoff_air_touch": wall_terms[aid]["wall_takeoff_air_touch"],
                "empty_wall_jump": wall_terms[aid]["empty_wall_jump"],
                "air_touch": air_touch_r,
                "air_dribble": air_dribble_r,
                "flip_reset": flip_reset_r,
                "multi_reset_bonus": multi_reset_r,
                "flip_after_reset": flip_after_reset_r,
                "musty_flick": musty_r,
                "maktuf_reset": maktuf_r,
                "arsenal_reset": arsenal_r,
                "freestyle_goal_bonus": freestyle_goal_r,
                **combo_r,
            }
            events[aid] = ev

        self.prev_ball_vel = np.array(ball_vel, dtype=np.float32)
        return out, events
