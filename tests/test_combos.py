import pytest

from src import event_bus
from src.config import load_config
from src.metrics import FreestyleMetricsLogger
from src.rewards.combined import ANNEALED_KEYS, FreestyleRewardSystem
from tests.test_rewards import _make_car, _make_state
from tests.test_strict_mechanics import Play, takeoff

NONE = (False, False, False, False)


@pytest.fixture(autouse=True)
def clear():
    event_bus.consume()
    yield
    event_bus.consume()


class Sequence:
    def __init__(self, cfg=None, multiplier=1.0):
        self.cfg = cfg or load_config()
        self.system = FreestyleRewardSystem(self.cfg)
        self.fs = self.system.freestyle
        self.mult = multiplier
        self.opp = _make_car(1, pos=(-3500, -4500, 17))
        initial = self.car()
        self.last = _make_state(initial, self.opp, (0, 500, 1040), (0, 500, 150))
        self.fs.reset(self.last)
        self.counts = {}
        self.rewards = []

    def car(self, touch=0, reset=False, land=False):
        if land:
            return _make_car(0, pos=(0, 450, 17), on_ground=True)
        if reset:
            return _make_car(0, pos=(0, 450, 900), vel=(0, 500, 100), on_ground=False,
                             has_jumped=False, has_flipped=False, ball_touches=touch,
                             wheels_contact=(True, True, True, True))
        return _make_car(0, pos=(0, 450, 900), vel=(0, 500, 100), on_ground=False,
                         has_jumped=True, has_flipped=True, ball_touches=touch, wheels_contact=NONE)

    def step(self, touch=0, reset=False, land=False, opponent=False, away=False):
        opp = _make_car(1, pos=(-3500, -4500, 17), ball_touches=int(opponent))
        ball = (0, 1500, 1040) if away else (0, 500, 1040)
        self.last = _make_state(self.car(touch, reset, land), opp, ball, (0, 500, 150))
        rewards, events = self.fs.compute(self.last, {0: self.mult, 1: 1.0})
        for k, v in events[0].items():
            self.counts[k] = self.counts.get(k, 0) + v
        self.rewards.append(rewards[0])
        return rewards[0], events[0]

    def count(self, key):
        return self.counts.get(key, 0)

    def dribble(self, steps=7, touch=True):
        self.step(touch=int(touch))
        for i in range(steps):
            self.step(touch=1 if touch and i % 5 == 4 else 0)


def test_dribble_into_reset_pays_once_and_uses_space_multiplier():
    s = Sequence(multiplier=0.25)
    s.dribble()
    r, e = s.step(touch=1, reset=True)
    assert e["flip_reset"] == 1
    assert e["combo_dribble_reset"] == 1
    assert r["combo_dribble_reset"] == pytest.approx(0.25)
    assert e["combo_takeoff_chain"] == 0
    s.dribble()
    s.step(touch=1, reset=True)
    assert s.count("combo_dribble_reset") == 1


@pytest.mark.parametrize("case", ["no_dribble", "short", "no_own_touch", "opponent", "land", "late", "reset_without_touch"])
def test_dribble_reset_requires_valid_possession(case):
    s = Sequence()
    if case == "short":
        s.dribble(steps=3)
    elif case == "no_own_touch":
        s.dribble(touch=False)
    elif case != "no_dribble":
        s.dribble()
    if case == "opponent":
        s.step(opponent=True)
    elif case == "land":
        s.step(land=True)
    elif case == "late":
        for _ in range(16):
            s.step(away=True)
    s.step(touch=0 if case == "reset_without_touch" else 1, reset=True)
    assert s.count("combo_dribble_reset") == 0


def air(p, touch=0, reset=False, land=False, opponent=False):
    p.opp = _make_car(1, pos=(-3500, -4500, 17), ball_touches=int(opponent))
    h = Sequence.car(None, touch=touch, reset=reset, land=land)
    return p.step(h, (0, 500, 1040), (0, 500, 150))


def chain_dribble(p, touch=True, steps=7):
    air(p, touch=int(touch))
    for i in range(steps):
        air(p, touch=int(touch and i % 5 == 4))


def test_wall_takeoff_dribble_reset_chain_and_metrics(tmp_path):
    p = Play()
    takeoff(p)
    assert p.count("wall_takeoff") == 1
    chain_dribble(p)
    st = air(p, touch=1, reset=True)
    assert p.count("combo_takeoff_dribble") == 1
    assert p.count("combo_takeoff_chain") == 1
    assert p.last["combo_takeoff_chain"] > 0

    logger = FreestyleMetricsLogger(p.cfg, tmp_path / "data", tmp_path / "checkpoints")
    logger.report_metrics([logger.collect_metrics(st)], None, 1)
    resumed = FreestyleMetricsLogger(p.cfg, tmp_path / "data", tmp_path / "checkpoints")
    assert resumed.extra_totals["combo_takeoff_chain"] == 1
    assert resumed.extra_totals["combo_dribble_reset"] == 1
    assert resumed.extra_totals["combo_takeoff_dribble"] == 1

    chain_dribble(p)
    air(p, touch=1, reset=True)
    assert p.count("combo_takeoff_chain") == 1
    assert p.count("combo_takeoff_dribble") == 1


@pytest.mark.parametrize("case", ["no_takeoff", "opponent", "land", "no_followup_touch", "early_reset", "random_bounce"])
def test_wall_chain_requires_ordered_uninterrupted_play(case):
    p = Play()
    if case == "no_takeoff":
        air(p)
    elif case == "random_bounce":
        takeoff(p, touch=False)
    else:
        takeoff(p)
        assert p.count("wall_takeoff") == 1
    if case == "early_reset":
        air(p, touch=1, reset=True)
    else:
        if case == "opponent":
            air(p, opponent=True)
        elif case == "land":
            air(p, land=True)
        chain_dribble(p, touch=case != "no_followup_touch")
        air(p, touch=1, reset=True)
    assert p.count("combo_takeoff_chain") == 0
    if case != "early_reset":
        assert p.count("combo_takeoff_dribble") == 0


def test_combo_cooldown_survives_landing():
    s = Sequence()
    s.dribble()
    s.step(touch=1, reset=True)
    s.step(land=True)
    s.dribble()
    s.step(touch=1, reset=True)
    assert s.count("flip_reset") == 2
    assert s.count("combo_dribble_reset") == 1

    s.step(land=True)
    for _ in range(45):
        s.step(land=True)
    s.step()
    s.dribble()
    s.step(touch=1, reset=True)
    assert s.count("combo_dribble_reset") == 2


def test_combo_weights_are_configurable_and_defaults_apply():
    cfg = load_config()
    cfg["rewards"]["combo_dribble_reset"] = 1.25
    del cfg["rewards"]["combo_takeoff_chain"]
    system = FreestyleRewardSystem(cfg)
    assert system.weights["combo_dribble_reset"] == 1.25
    assert system.weights["combo_takeoff_chain"] == 4.0
    assert "combo_takeoff_dribble" in ANNEALED_KEYS
    assert "combo_dribble_reset" not in ANNEALED_KEYS
    assert "combo_takeoff_chain" not in ANNEALED_KEYS
