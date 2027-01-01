"""Factory for building the RLGym v2 environment for rlgym-ppo."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from rlgym.api import RLGym
from rlgym.rocket_league.done_conditions import (
    AnyCondition,
    GoalCondition,
    NoTouchTimeoutCondition,
    TimeoutCondition,
)
from rlgym_ppo.util import RLGymV2GymWrapper

from .config import load_config, resolve_project_path
from .curriculum import build_state_mutator
from .obs_action import build_action_parser, build_obs_builder
from .rewards import FreestyleRewardSystem


def has_collision_meshes(mesh_dir: Path) -> bool:
    """Return True if mesh_dir exists and contains RocketSim collision mesh files."""
    if not mesh_dir.exists() or not mesh_dir.is_dir():
        return False
    return any(mesh_dir.rglob("*.cmf"))


def init_rocketsim(mesh_dir: Path) -> None:
    """Initialize RocketSim with the given collision_meshes directory."""
    try:
        import rocketsim as rsim
    except ModuleNotFoundError as exc:
        if exc.name != 'rocketsim':
            raise
        import RocketSim as rsim

    if not has_collision_meshes(mesh_dir):
        raise FileNotFoundError(
            f"RocketSim collision meshes not found in '{mesh_dir}'.\n"
            "Run 'python scripts/dump_meshes.py' (or Setup in Start.bat) while Rocket League is installed "
            "to dump your own collision meshes from your Rocket League installation."
        )
    try:
        rsim.init(str(mesh_dir))
    except Exception:
        pass


def build_rlgym_env(
    cfg: Optional[Dict[str, Any]] = None,
    forced_stage: Optional[int] = None,
    use_mock_sim: bool = False,
) -> RLGymV2GymWrapper:
    """Build and wrap the full RLGym v2 environment."""
    if cfg is None:
        cfg = load_config()

    env_cfg = cfg.get("environment", {})
    paths_cfg = cfg.get("paths", {})

    mesh_dir = resolve_project_path(paths_cfg.get("collision_meshes", "collision_meshes"))
    data_dir = resolve_project_path(paths_cfg.get("data_dir", "data"))
    progress_file = data_dir / "progress.json"

    if use_mock_sim:
        from .mock_sim import MockRocketSimEngine

        engine = MockRocketSimEngine()
    else:
        init_rocketsim(mesh_dir)
        from rlgym.rocket_league.sim import RocketSimEngine

        engine = RocketSimEngine(rlbot_delay=bool(env_cfg.get("rlbot_delay", True)))

    obs_builder = build_obs_builder(cfg)
    action_parser = build_action_parser(cfg)
    state_mutator = build_state_mutator(cfg, progress_file=progress_file, forced_stage=forced_stage)
    reward_fn = FreestyleRewardSystem(cfg, progress_file=progress_file)

    no_touch_s = float(env_cfg.get("no_touch_timeout_seconds", 25.0))
    game_s = float(env_cfg.get("game_timeout_seconds", 180.0))
    termination_cond = GoalCondition()
    truncation_cond = AnyCondition(
        NoTouchTimeoutCondition(timeout_seconds=no_touch_s),
        TimeoutCondition(timeout_seconds=game_s),
    )

    rlgym_env = RLGym(
        state_mutator=state_mutator,
        obs_builder=obs_builder,
        action_parser=action_parser,
        reward_fn=reward_fn,
        termination_cond=termination_cond,
        truncation_cond=truncation_cond,
        transition_engine=engine,
    )
    return RLGymV2GymWrapper(rlgym_env)
