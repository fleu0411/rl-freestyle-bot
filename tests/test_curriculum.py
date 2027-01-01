"""Unit tests for the 4-stage curriculum and all 6 scenario mutators."""
from __future__ import annotations

import numpy as np
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator

from src.config import load_config
from src.curriculum import FreestyleCurriculumMutator, get_stage_info
from src.mock_sim import MockRocketSimEngine


def test_curriculum_stage_progression():
    cfg = load_config()
    cc = cfg["curriculum"]
    assert get_stage_info(0, cc)[0] == 1
    assert get_stage_info(cc["stage_2_start_ts"], cc)[0] == 2
    assert get_stage_info(cc["stage_3_start_ts"], cc)[0] == 3
    assert get_stage_info(cc["stage_4_start_ts"], cc)[0] == 4


def test_all_scenarios_produce_valid_states():
    cfg = load_config()
    engine = MockRocketSimEngine()
    size_mut = FixedTeamSizeMutator(blue_size=1, orange_size=1)

    for stage in (1, 2, 3, 4):
        mut = FreestyleCurriculumMutator(cfg, forced_stage=stage)
        for _ in range(15):
            gs = engine.create_base_state()
            shared = {}
            size_mut.apply(gs, shared)
            mut.apply(gs, shared)
            assert len(gs.cars) == 2
            assert np.all(np.isfinite(gs.ball.position))
            assert np.all(np.isfinite(gs.ball.linear_velocity))
            for car in gs.cars.values():
                assert np.all(np.isfinite(car.physics.position))
                assert 0.0 <= car.boost_amount <= 100.0
