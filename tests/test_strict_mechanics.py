"""Regression tests for strict v1.0.1 mechanic detection and dashboard counting."""
import math

import numpy as np
import pytest
from rlgym.rocket_league import common_values

from src import event_bus
from src.config import load_config
from src.metrics import FreestyleMetricsLogger
from src.rewards.combined import FreestyleRewardSystem
from tests.test_rewards import _make_car, _make_state

W = float(common_values.SIDE_WALL_X)
NONE = (False,) * 4


class Play:
    def __init__(self, initial=None, ball=(W - 100, 0, 750)):
        self.cfg = load_config()
        self.rf = FreestyleRewardSystem(self.cfg)
        self.opp = _make_car(1, pos=(-3500, -4500, 17), vel=(0, 300, 0))
        self.shared = {}
        self.rf.reset([0, 1], self.state(initial or wall_car(), ball, (0, 300, 300)), self.shared)
        self.last = {}
        event_bus.consume()

    def state(self, car, ball, bvel=( -300, 300, 300)):
        return _make_state(car, self.opp, ball_pos=ball, ball_vel=bvel)

    def step(self, car, ball, bvel=(-300, 300, 300)):
        st = self.state(car, ball, bvel)
        self.rf.get_rewards([0, 1], st, {0: False, 1: False}, {0: False, 1: False}, self.shared)
        self.last = self.shared["reward_breakdown"][0]
        return st

    def count(self, key):
        return self.shared["freestyle_events"].get(key, 0)


def wall_car(z=550, vel=(0, 300, 350), touch=0):
    return _make_car(0, pos=(W - 20, 0, z), vel=vel, roll=-math.pi / 2, on_ground=True, ball_touches=touch)


def air_car(dx=100, z=600, y=0, touch=0, jump=True, vel=(-300, 300, 350)):
    return _make_car(
        0, pos=(W - dx, y, z), vel=vel, roll=-math.pi / 2,
        on_ground=False, wheels_contact=NONE, ball_touches=touch,
        has_jumped=jump,
    )


def takeoff(p, touch=True, follow_air_touch=False, jump=True, distance=150):
    states = [p.step(wall_car(touch=int(touch)), (W - 110, 0, 750))]
    for i in range(7):
        dx = 100 + i * 30
        c = air_car(dx=dx, z=600 + i * 20, y=i * 20, jump=jump)
        states.append(p.step(c, (W - dx - distance * 0.5, i * 20, 600 + i * 20 + distance * 0.5)))
    if follow_air_touch:
        c = air_car(dx=300, z=730, y=120, touch=1, jump=jump)
        states.append(p.step(c, (W - 400, 120, 850)))
    return states


def test_random_wall_bounce_near_car_is_not_takeoff(tmp_path):
    p = Play()
    logger = FreestyleMetricsLogger(p.cfg, tmp_path / "data", tmp_path / "ck")
    logger._collect_metrics(takeoff(p, touch=False)[0])  # may be empty
    collected = []
    p2 = Play()
    for st in takeoff(p2, touch=False, follow_air_touch=False):
        collected.append(logger.collect_metrics(st))
    assert p.count("wall_takeoff") == 0
    assert p2.count("wall_takeoff") == 0
    logger.report_metrics(collected, None, 1000)
    assert logger.totals["wall_takeoffs"] == 0

    # A car near the wall but not driving on it touches a bouncing ball: still no takeoff.
    p = Play(initial=air_car(dx=200, jump=False))
    p.step(air_car(dx=200, touch=1, jump=False), (W - 110, 0, 700))
    for _ in range(10):
        p.step(air_car(dx=230, jump=False), (W - 300, 0, 720))
    assert p.count("wall_takeoff") == 0


def test_proper_takeoff_counts_once_and_matches_dashboard(tmp_path):
    p = Play()
    logger = FreestyleMetricsLogger(p.cfg, tmp_path / "data", tmp_path / "ck")
    collected = []
    for st in takeoff(p, follow_air_touch=True):
        collected.append(logger.collect_metrics(st))
    assert p.count("wall_takeoff") == 1
    assert p.count("wall_takeoff_air_touch") == 1
    assert p.last.get("wall_takeoff_air_touch", 0) > 0

    # Immediate repeat is blocked by the cooldown.
    p.step(wall_car(), (W - 100, 0, 750), (0, 300, 300))
    takeoff(p, follow_air_touch=True)
    assert p.count("wall_takeoff") == 1
    event_bus.consume()

    logger.report_metrics(collected, None, 1000)
    assert logger.totals["wall_takeoffs"] == 1
    assert logger.extra_totals["wall_takeoff_air_touch"] == 1
    assert logger.totals["air_touches"] == 1


@pytest.mark.parametrize("kwargs", [
    {"jump": False},
    {"distance": 700},
])
def test_takeoff_requires_jump_and_close_following(kwargs):
    p = Play()
    takeoff(p, **kwargs)
    assert p.count("wall_takeoff") == 0


def test_late_jump_and_ball_staying_on_wall_do_not_count():
    p = Play()
    p.step(wall_car(touch=1), (W - 110, 0, 750))
    for _ in range(9):
        p.step(wall_car(), (W - 150, 0, 760))
    for i in range(8):
        p.step(air_car(dx=100 + i * 10), (W - 200 - i * 10, 0, 720))
    assert p.count("wall_takeoff") == 0

    p = Play()
    p.step(wall_car(touch=1), (W - 92, 0, 750), (0, 300, 300))
    for i in range(10):
        p.step(air_car(dx=90 + i * 5), (W - 92, 0, 750), (0, 300, 300))
    assert p.count("wall_takeoff") == 0


def test_empty_wall_jump_is_penalized_once():
    p = Play(ball=(0, 0, 100))
    penalties = []
    for i in range(15):
        p.step(air_car(dx=80 + i * 20, z=700, vel=(-300, 300, 200)), (0, 0, 100), (0, 0, 0))
        if "empty_wall_jump" in p.last:
            penalties.append(p.last["empty_wall_jump"])
    assert penalties == [pytest.approx(load_config()['rewards']['empty_wall_jump'])]
    assert p.count("wall_takeoff") == 0
    assert p.count("empty_wall_jump") == 1


def test_normal_wall_drive_down_and_falling_are_not_penalized():
    p = Play(ball=(0, 0, 100))
    for z in range(540, 150, -40):
        p.step(wall_car(z=z, vel=(0, 300, -600)), (0, 0, 100))
        assert "empty_wall_jump" not in p.last
    for z in (120, 80, 40, 17):
        p.step(_make_car(0, pos=(W - 200, 0, z), vel=(0, 300, 0)), (0, 0, 100))
    assert p.count("empty_wall_jump") == 0

    # Drifting/falling off the wall without jumping is a recovery.
    p = Play(ball=(0, 0, 100))
    for i in range(12):
        p.step(air_car(dx=80 + i * 10, z=650 - i * 20, jump=False, vel=(-150, 300, -300)), (0, 0, 100))
    assert p.count("empty_wall_jump") == 0


def test_jump_that_lands_or_touches_ball_is_not_penalized():
    for mode in ("land", "touch"):
        p = Play(ball=(0, 0, 100))
        p.step(air_car(dx=100, z=650), (0, 0, 100))
        if mode == "land":
            p.step(_make_car(0, pos=(W - 200, 0, 17), vel=(0, 500, 0)), (0, 0, 100))
        else:
            p.step(air_car(dx=150, z=670, touch=1), (W - 270, 0, 720))
        for i in range(12):
            p.step(air_car(dx=200 + i * 10, z=670), (0, 0, 100))
        assert p.count("empty_wall_jump") == 0


def test_air_touches_require_distinct_sustained_flight():
    p = Play(initial=_make_car(0, pos=(0, 0, 17)), ball=(0, 100, 300))
    # Contact on the very first step off the ground is not a controlled air touch.
    p.step(_make_car(0, pos=(0, 0, 230), on_ground=False, wheels_contact=NONE, ball_touches=1, vel=(0, 400, 200)),
           (0, 100, 350), (0, 500, 200))
    assert p.count("air_touch") == 0

    p.rf.reset([0, 1], p.state(_make_car(0, pos=(0, 0, 600), on_ground=False, wheels_contact=NONE), (0, 300, 700), (0, 500, 100)), p.shared)
    p.shared["freestyle_events"]["air_touch"] = 0
    for i in range(12):
        p.step(_make_car(0, pos=(0, 0, 600), on_ground=False, wheels_contact=NONE, ball_touches=1 if i >= 3 else 0, vel=(0, 400, 100)),
               (0, 100, 700), (0, 500, 100))
    assert p.count("air_touch") == 1  # continuous contact is one touch


def test_proximity_does_not_create_resets_or_named_mechanics():
    initial = _make_car(0, pos=(0, 0, 800), on_ground=False, wheels_contact=NONE, has_jumped=True, has_flipped=True)
    p = Play(initial=initial, ball=(0, 100, 900))
    for i in range(20):
        # Even regaining a flag without touching the ball is not a reset.
        c = _make_car(0, pos=(0, 0, 800), on_ground=False,
                      wheels_contact=(True,) * 4, has_jumped=(i % 2 == 0), has_flipped=(i % 2 == 0),
                      roll=math.pi)
        p.step(c, (0, 100, 900), (0, 300, 400))
    for key in ("flip_reset", "maktuf", "arsenal", "musty"):
        assert p.count(key) == 0


def test_front_flip_is_not_a_musty():
    initial = _make_car(0, pos=(0, 0, 400), on_ground=False, wheels_contact=NONE)
    p = Play(initial=initial, ball=(0, 120, 480))
    c = _make_car(0, pos=(0, 0, 400), on_ground=False, wheels_contact=NONE,
                  is_flipping=True, ball_touches=1, roll=math.pi)
    c.flip_torque = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    p.step(c, (0, 120, 480), (0, 1600, 300))
    assert p.count("musty") == 0


def test_speed_noise_without_a_flip_is_not_a_dash(tmp_path):
    p = Play(initial=_make_car(0, pos=(0, 0, 80), on_ground=False, wheels_contact=NONE, vel=(0, 800, -100)))
    logger = FreestyleMetricsLogger(p.cfg, tmp_path / "d", tmp_path / "c")
    data = []
    for i in range(10):
        speed = 900 if i % 2 == 0 else 1600
        c = wall_car(z=500, vel=(0, speed, 0))
        data.append(logger.collect_metrics(p.step(c, (0, 0, 100))))
    logger.report_metrics(data, None, 100)
    assert logger.totals["dashes"] == 0
    for key in ("wave_dash", "zap_dash", "wall_dash", "chain_dash"):
        assert p.count(key) == 0


def test_terminal_event_snapshot_survives_reset():
    p = Play()
    takeoff(p)
    p.rf.reset([0, 1], p.state(wall_car(), (W - 100, 0, 750), (0, 0, 0)), p.shared)
    assert event_bus.consume()["wall_takeoff"] == 1
    assert event_bus.consume() is None


def test_old_config_gets_new_penalties_and_keeps_network():
    cfg = load_config()
    del cfg["rewards"]["empty_wall_jump"]
    del cfg["rewards"]["wall_takeoff_air_touch"]
    del cfg["wall_takeoff_detection"]
    rf = FreestyleRewardSystem(cfg)
    assert rf.weights["empty_wall_jump"] == -0.15
    assert rf.weights["wall_takeoff_air_touch"] == 1.2
    assert cfg["ppo"]["policy_layer_sizes"] == [512, 512, 512]
    assert cfg["environment"]["action_repeat"] == 8
