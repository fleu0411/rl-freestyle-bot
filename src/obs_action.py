"""Shared observation builder and action parser used by BOTH training and RLBot v5."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
from rlgym.rocket_league import common_values
from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
from rlgym.rocket_league.obs_builders import DefaultObs


def build_obs_builder(cfg: Dict[str, Any]) -> DefaultObs:
    """
    Build the exact DefaultObs used during both training and RLBot inference.
    Uses zero_padding=team_size so observation dimensionality is fixed and always
    includes opponent car state (position, orientation, velocity, boost, ground/supersonic).
    """
    team_size = int(cfg.get("environment", {}).get("team_size", 1))
    return DefaultObs(
        zero_padding=team_size,
        pos_coef=np.asarray(
            [
                1.0 / common_values.SIDE_WALL_X,
                1.0 / common_values.BACK_NET_Y,
                1.0 / common_values.CEILING_Z,
            ],
            dtype=np.float32,
        ),
        ang_coef=1.0 / np.pi,
        lin_vel_coef=1.0 / common_values.CAR_MAX_SPEED,
        ang_vel_coef=1.0 / common_values.CAR_MAX_ANG_VEL,
        boost_coef=1.0 / 100.0,
    )


def build_action_parser(cfg: Dict[str, Any]) -> RepeatAction:
    """
    90-action discrete lookup table (proven by Nexto/Seer/RLGym community)
    paired with tick_skip (default 8 = 15 Hz decisions).
    """
    repeats = int(cfg.get("environment", {}).get("action_repeat", 8))
    return RepeatAction(LookupTableAction(), repeats=repeats)


def get_lookup_table() -> np.ndarray:
    """Return the (90, 8) controller lookup table array."""
    return np.asarray(LookupTableAction()._lookup_table, dtype=np.float32)
