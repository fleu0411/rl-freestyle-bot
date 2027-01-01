"""Utilities for finding, inspecting, and loading rlgym-ppo checkpoints."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from rlgym_ppo.ppo import DiscreteFF


@dataclass
class CheckpointInfo:
    path: Path
    timesteps: int
    policy_path: Path
    bookkeeping: Dict[str, Any]
    backend: str = "rlgym-ppo"


def list_checkpoints(checkpoints_root: str | Path) -> List[CheckpointInfo]:
    """
    Recursively discover all valid rlgym-ppo checkpoints under checkpoints_root,
    sorted by cumulative timesteps ascending.
    """
    root = Path(checkpoints_root)
    if not root.exists():
        return []

    found: List[CheckpointInfo] = []
    for policy_file in root.rglob("PPO_POLICY.pt"):
        ckpt_dir = policy_file.parent
        bk_file = ckpt_dir / "BOOK_KEEPING_VARS.json"
        bk: Dict[str, Any] = {}
        ts = 0
        if bk_file.exists():
            try:
                bk = json.loads(bk_file.read_text(encoding="utf-8"))
                ts = int(bk.get("cumulative_timesteps", 0))
            except Exception:
                ts = 0
        if ts == 0 and ckpt_dir.name.isdigit():
            ts = int(ckpt_dir.name)
        found.append(CheckpointInfo(path=ckpt_dir, timesteps=ts, policy_path=policy_file, bookkeeping=bk))

    for policy_file in root.rglob("POLICY.lt"):
        ckpt_dir = policy_file.parent
        stats_file = ckpt_dir / "RUNNING_STATS.json"
        bk: Dict[str, Any] = {}
        ts = 0
        if stats_file.exists():
            try:
                bk = json.loads(stats_file.read_text(encoding="utf-8"))
                ts = int(bk.get("total_timesteps", 0))
            except Exception:
                ts = 0
        if ts == 0 and ckpt_dir.name.isdigit():
            ts = int(ckpt_dir.name)
        found.append(CheckpointInfo(path=ckpt_dir, timesteps=ts, policy_path=policy_file, bookkeeping=bk, backend="gigalearncpp"))

    found.sort(key=lambda c: (c.timesteps, str(c.path)))
    return found


def find_latest_checkpoint(checkpoints_root: str | Path) -> Optional[CheckpointInfo]:
    """Return the checkpoint with the highest cumulative timesteps, or None."""
    ckpts = list_checkpoints(checkpoints_root)
    return ckpts[-1] if ckpts else None


def infer_policy_architecture(state_dict: Dict[str, torch.Tensor]) -> Tuple[int, int, Tuple[int, ...]]:
    """
    Infer (obs_dim, n_actions, hidden_layer_sizes) directly from a saved
    DiscreteFF state_dict so bot inference never mismatches config edits.
    """
    linear_weights = [
        (k, v)
        for k, v in state_dict.items()
        if k.startswith("model.") and k.endswith(".weight") and v.ndim == 2
    ]
    # Sort by layer index in model.<idx>.weight
    linear_weights.sort(key=lambda kv: int(kv[0].split(".")[1]))
    if not linear_weights:
        raise ValueError("Invalid PPO_POLICY.pt: no linear weights found.")

    obs_dim = int(linear_weights[0][1].shape[1])
    n_actions = int(linear_weights[-1][1].shape[0])
    hidden_sizes = tuple(int(w.shape[0]) for _, w in linear_weights[:-1])
    return obs_dim, n_actions, hidden_sizes


class PolicyRunner:
    """Loads a saved rlgym-ppo DiscreteFF checkpoint and runs fast CPU/GPU inference."""

    def __init__(
        self,
        checkpoint: CheckpointInfo,
        device: str = "cpu",
        deterministic: bool = True,
    ) -> None:
        self.checkpoint = checkpoint
        self.device = device
        self.deterministic = deterministic

        state_dict = torch.load(checkpoint.policy_path, map_location=device, weights_only=True)
        obs_dim, n_actions, hidden_sizes = infer_policy_architecture(state_dict)
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden_sizes = hidden_sizes

        self.policy = DiscreteFF(obs_dim, n_actions, hidden_sizes, device=device)
        self.policy.load_state_dict(state_dict)
        self.policy.eval()

        # Optional obs standardization stats if trained with standardize_obs=True
        self.obs_mean: Optional[np.ndarray] = None
        self.obs_std: Optional[np.ndarray] = None
        obs_stats = checkpoint.bookkeeping.get("obs_running_stats")
        if isinstance(obs_stats, dict) and "mean" in obs_stats and "var" in obs_stats:
            self.obs_mean = np.asarray(obs_stats["mean"], dtype=np.float32)
            self.obs_std = np.sqrt(np.asarray(obs_stats["var"], dtype=np.float32) + 1e-8)

    def normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32)
        if self.obs_mean is not None and self.obs_std is not None and arr.shape == self.obs_mean.shape:
            arr = np.clip((arr - self.obs_mean) / self.obs_std, -10.0, 10.0)
        return arr

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> int:
        norm = self.normalize_obs(obs)
        action, _ = self.policy.get_action(norm, deterministic=self.deterministic)
        if isinstance(action, torch.Tensor):
            return int(action.item())
        return int(action)
