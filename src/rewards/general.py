"""General SSL-foundation rewards: goals, ball-to-goal, touch quality, boost, demos, kickoff, shadow defense, safe clears, idle penalty."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import GameState

from .helpers import (
    attack_goal_pos,
    nearest_opponent_distance,
    own_goal_pos,
    safe_norm,
    safe_unit,
)


class GeneralRewards:
    """Stateful tracker computing all general competitive Rocket League rewards."""

    def __init__(self, step_dt: float = 8.0 / 120.0) -> None:
        self.step_dt = step_dt
        self.reset_state()

    def reset_state(self) -> None:
        self.prev_boost: Dict[Any, float] = {}
        self.prev_ball_vel: np.ndarray = np.zeros(3, dtype=np.float32)
        self.prev_demoed: Dict[Any, bool] = {}
        self.last_touch_step: Dict[Any, int] = {}
        self.step_count: int = 0
        self.kickoff_touched: bool = False

    def reset(self, state: GameState) -> None:
        self.reset_state()
        self.prev_ball_vel = np.array(state.ball.linear_velocity, dtype=np.float32)
        for aid, car in state.cars.items():
            self.prev_boost[aid] = float(car.boost_amount)
            self.prev_demoed[aid] = bool(car.is_demoed)
            self.last_touch_step[aid] = -999

    def compute(
        self,
        state: GameState,
        pressure_mults: Dict[Any, float],
    ) -> Dict[Any, Dict[str, float]]:
        self.step_count += 1
        ball_pos = state.ball.position
        ball_vel = state.ball.linear_velocity
        delta_ball_vel = safe_norm(ball_vel - self.prev_ball_vel)

        # Detect kickoff phase: ball near center within first ~3.5s
        in_kickoff = (
            not self.kickoff_touched
            and self.step_count * self.step_dt <= 3.5
            and safe_norm(ball_pos[:2]) < 250.0
        )

        # Identify newly demoed cars
        newly_demoed = {
            aid for aid, car in state.cars.items()
            if car.is_demoed and not self.prev_demoed.get(aid, False)
        }

        out: Dict[Any, Dict[str, float]] = {}

        for aid, car in state.cars.items():
            terms: Dict[str, float] = {}
            att_goal = attack_goal_pos(car)
            def_goal = own_goal_pos(car)
            p_mult = pressure_mults.get(aid, 1.0)

            # 1. Goal scored / conceded
            goal_r = 0.0
            if state.goal_scored:
                if state.scoring_team == car.team_num:
                    goal_r = 1.0
                else:
                    goal_r = -1.0
            terms["goal_scored"] = goal_r

            # 2. Velocity ball to goal
            to_att = safe_unit(att_goal - ball_pos)
            vel_to_goal = float(np.dot(ball_vel, to_att)) / common_values.BALL_MAX_SPEED
            terms["velocity_ball_to_goal"] = float(np.clip(vel_to_goal, -1.0, 1.0))

            # 3. Touch quality (height + impulse, with anti-farming cooldown of 4 steps)
            touch_r = 0.0
            if car.ball_touches > 0:
                self.kickoff_touched = True
                if self.step_count - self.last_touch_step.get(aid, -999) >= 4:
                    impulse_score = min(1.0, delta_ball_vel / 1800.0)
                    height_score = min(1.0, max(0.0, (float(ball_pos[2]) - 93.0) / 1400.0))
                    # Reward purposeful touches, especially aerial/hard hits
                    touch_r = 0.35 + 0.65 * impulse_score + 0.50 * height_score
                    self.last_touch_step[aid] = self.step_count
            terms["touch_quality"] = touch_r

            # 4. Boost pickup & discipline
            prev_b = self.prev_boost.get(aid, float(car.boost_amount))
            curr_b = float(car.boost_amount)
            boost_delta = curr_b - prev_b
            if boost_delta > 1.0:
                # Sqrt scaling values picking up boost when low more than topping off at 90%
                boost_pickup = (np.sqrt(max(curr_b, 0.0) / 100.0) - np.sqrt(max(prev_b, 0.0) / 100.0))
            else:
                boost_pickup = 0.0
            terms["boost_pickup"] = float(max(0.0, boost_pickup))

            # Small discipline bonus for keeping a healthy reserve; tiny penalty for boosting while already supersonic on ground
            car_speed = safe_norm(car.physics.linear_velocity)
            discipline = float(np.sqrt(max(curr_b, 0.0) / 100.0)) * 0.5
            if car.is_boosting and car.is_supersonic and car.on_ground:
                discipline -= 0.5
            terms["boost_discipline"] = discipline

            # 5. Demos & bumps
            demo_r = 0.0
            bump_r = 0.0
            if aid in newly_demoed:
                demo_r -= 1.0
            if car.bump_victim_id is not None:
                victim = state.cars.get(car.bump_victim_id)
                if victim is not None and victim.team_num != car.team_num:
                    if car.bump_victim_id in newly_demoed:
                        demo_r += 1.0
                    else:
                        bump_r += 1.0
            terms["demo_opponent"] = demo_r
            terms["bump_opponent"] = bump_r

            # 6. Kickoff speedflip / fast approach
            kickoff_r = 0.0
            if in_kickoff and not car.is_demoed:
                to_ball = safe_unit(ball_pos - car.physics.position)
                vel_toward_ball = float(np.dot(car.physics.linear_velocity, to_ball))
                if vel_toward_ball > 900.0:
                    kickoff_r = (vel_toward_ball / common_values.CAR_MAX_SPEED)
                    if car.is_flipping or car.is_supersonic:
                        kickoff_r *= 1.35
                if car.ball_touches > 0:
                    kickoff_r += 1.0
            terms["kickoff_speedflip"] = kickoff_r

            # 7. Shadow defense / positioning when opponent is closer to ball
            shadow_r = 0.0
            my_dist_ball = safe_norm(car.physics.position - ball_pos)
            opp_dist_ball = nearest_opponent_distance(aid, state)
            if opp_dist_ball < my_dist_ball and not car.is_demoed:
                # Ideal shadow spot: between ball and own net
                ball_to_own = safe_unit(def_goal - ball_pos)
                ball_to_car = safe_unit(car.physics.position - ball_pos)
                goal_side = float(np.dot(ball_to_own, ball_to_car))
                if goal_side > 0.4 and 600.0 < my_dist_ball < 2600.0:
                    shadow_r = goal_side * p_mult
            terms["shadow_positioning"] = shadow_r

            # 8. Safe clear / quick shot under pressure (scaled up when opponent is close)
            safe_clear_r = 0.0
            if car.ball_touches > 0 and p_mult > 1.05:
                # Reward clearing away from own net or shooting toward opponent net under pressure
                clear_dir = safe_unit(att_goal - ball_pos)
                clear_vel = float(np.dot(ball_vel, clear_dir)) / common_values.BALL_MAX_SPEED
                if clear_vel > 0.15:
                    safe_clear_r = clear_vel * p_mult
            terms["safe_clear_under_pressure"] = safe_clear_r

            # 9. Idle penalty (discourage standing still / camping)
            idle_r = 0.0
            if not car.is_demoed and car_speed < 120.0:
                idle_r = 1.0  # multiplied by negative weight in config.yaml
            terms["idle_penalty"] = idle_r

            out[aid] = terms

        # Update history
        self.prev_ball_vel = np.array(ball_vel, dtype=np.float32)
        for aid, car in state.cars.items():
            self.prev_boost[aid] = float(car.boost_amount)
            self.prev_demoed[aid] = bool(car.is_demoed)

        return out
