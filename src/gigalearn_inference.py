"""
Direct Python inference loader for GigaLearnCPP checkpoints (POLICY.lt / SHARED_HEAD.lt)
plus exact 1:1 ports of RLGymCPP's DefaultObs (89 dims for 1v1) and DefaultAction (90 actions + mask).

Works with any PyTorch 2.x version (reads LibTorch zip tensor storage directly without torch.jit.load).
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import Car, GameState, PhysicsObject

POS_COEF = np.array(
    [1.0 / common_values.SIDE_WALL_X, 1.0 / common_values.BACK_WALL_Y, 1.0 / common_values.CEILING_Z],
    dtype=np.float32,
)
VEL_COEF = np.float32(1.0 / common_values.CAR_MAX_SPEED)
ANG_VEL_COEF = np.float32(1.0 / common_values.CAR_MAX_ANG_VEL)


def _invert_vec(v: np.ndarray) -> np.ndarray:
    return np.array([-v[0], -v[1], v[2]], dtype=np.float32)


def _invert_rot_forward_up(phys: PhysicsObject, inv: bool) -> Tuple[np.ndarray, np.ndarray]:
    fwd = np.asarray(phys.forward, dtype=np.float32)
    up = np.asarray(phys.up, dtype=np.float32)
    if inv:
        return _invert_vec(fwd), _invert_vec(up)
    return fwd, up


def _add_player_to_obs(out: List[float], car: Car, inv: bool) -> None:
    pos = np.asarray(car.physics.position, dtype=np.float32)
    vel = np.asarray(car.physics.linear_velocity, dtype=np.float32)
    ang = np.asarray(car.physics.angular_velocity, dtype=np.float32)
    if inv:
        pos = _invert_vec(pos)
        vel = _invert_vec(vel)
        ang = _invert_vec(ang)
    fwd, up = _invert_rot_forward_up(car.physics, inv)

    out.extend((pos * POS_COEF).tolist())
    out.extend(fwd.tolist())
    out.extend(up.tolist())
    out.extend((vel * VEL_COEF).tolist())
    out.extend((ang * ANG_VEL_COEF).tolist())

    out.append(float(car.boost_amount) / 100.0)
    out.append(1.0 if bool(car.on_ground) else 0.0)
    has_flip_or_jump = bool(car.on_ground or car.has_flip or car.can_flip)
    out.append(1.0 if has_flip_or_jump else 0.0)
    out.append(1.0 if bool(car.is_demoed) else 0.0)


def build_rlgc_default_obs(
    agent_id: Any,
    state: GameState,
    prev_action: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact 1:1 port of RLGymCPP's RLGC::DefaultObs::BuildObs (89 dims for 1v1)."""
    player = state.cars[agent_id]
    inv = int(player.team_num) == common_values.ORANGE_TEAM

    bpos = np.asarray(state.ball.position, dtype=np.float32)
    bvel = np.asarray(state.ball.linear_velocity, dtype=np.float32)
    bang = np.asarray(state.ball.angular_velocity, dtype=np.float32)
    if inv:
        bpos = _invert_vec(bpos)
        bvel = _invert_vec(bvel)
        bang = _invert_vec(bang)

    obs: List[float] = []
    obs.extend((bpos * POS_COEF).tolist())
    obs.extend((bvel * VEL_COEF).tolist())
    obs.extend((bang * ANG_VEL_COEF).tolist())

    if prev_action is None:
        obs.extend([0.0] * 8)
    else:
        pa = np.asarray(prev_action, dtype=np.float32).flatten()
        obs.extend(pa[:8].tolist() + [0.0] * max(0, 8 - len(pa)))

    timers = np.asarray(state.boost_pad_timers, dtype=np.float32)
    pads_active = (timers <= 0.0).astype(np.float32)
    if inv:
        # RocketSim inverted boost pad order is reversed (33 - i)
        pads_active = pads_active[::-1]
    obs.extend(pads_active[: len(common_values.BOOST_LOCATIONS)].tolist())

    _add_player_to_obs(obs, player, inv)

    teammates: List[float] = []
    opponents: List[float] = []
    for oid, other in state.cars.items():
        if oid == agent_id:
            continue
        if int(other.team_num) == int(player.team_num):
            _add_player_to_obs(teammates, other, inv)
        else:
            _add_player_to_obs(opponents, other, inv)

    obs.extend(teammates)
    obs.extend(opponents)
    return np.asarray(obs, dtype=np.float32)


def get_rlgc_lookup_table() -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Exact 1:1 port of RLGymCPP's RLGC::DefaultAction table (90 actions) and masks."""
    actions: List[List[float]] = []
    for throttle in (-1.0, 0.0, 1.0):
        for steer in (-1.0, 0.0, 1.0):
            for boost in (0.0, 1.0):
                for handbrake in (0.0, 1.0):
                    if boost == 1.0 and throttle != 1.0:
                        continue
                    actions.append([throttle, steer, 0.0, steer, 0.0, 0.0, boost, handbrake])

    num_ground = len(actions)

    for pitch in (-1.0, 0.0, 1.0):
        for yaw in (-1.0, 0.0, 1.0):
            for roll in (-1.0, 0.0, 1.0):
                for jump in (0.0, 1.0):
                    for boost in (0.0, 1.0):
                        if jump == 1.0 and yaw != 0.0:
                            continue
                        if pitch == 0.0 and roll == 0.0 and jump == 0.0:
                            continue
                        handbrake = 1.0 if (jump == 1.0 and (pitch != 0.0 or yaw != 0.0 or roll != 0.0)) else 0.0
                        actions.append([boost, yaw, pitch, yaw, roll, jump, boost, handbrake])

    arr = np.asarray(actions, dtype=np.float32)
    n = len(arr)
    ground_mask = np.zeros(n, dtype=bool)
    air_mask = np.zeros(n, dtype=bool)
    jump_mask = np.zeros(n, dtype=bool)
    boost_mask = np.zeros(n, dtype=bool)

    for i, a in enumerate(arr):
        if a[5] > 0.5:
            jump_mask[i] = True
        if a[6] > 0.5:
            boost_mask[i] = True
        if i < num_ground:
            ground_mask[i] = True
            if a[0] == a[6] and (a[3] != 0.0) == (a[7] > 0.5):
                air_mask[i] = True
        elif i > num_ground and a[5] <= 0.5:
            air_mask[i] = True

    masks = {
        "ground": ground_mask,
        "air": air_mask,
        "jump": jump_mask,
        "boost": boost_mask,
    }
    return arr, masks


def get_rlgc_action_mask(car: Car, masks: Dict[str, np.ndarray]) -> np.ndarray:
    """Exact 1:1 port of RLGymCPP's DefaultAction::GetActionMask."""
    result = np.zeros_like(masks["ground"], dtype=bool)
    if bool(car.on_ground):
        result |= masks["ground"]
    else:
        result |= masks["air"]
    if float(car.boost_amount) <= 0.0:
        result &= ~masks["boost"]
    has_flip_or_jump = bool(car.on_ground or car.has_flip or car.can_flip)
    if has_flip_or_jump:
        result |= masks["jump"]
    return result


def _read_lt_tensors(lt_path: Path) -> List[np.ndarray]:
    """Read raw float32 tensors archive/data/0..N-1 in order from a LibTorch .lt zip."""
    tensors: List[np.ndarray] = []
    with zipfile.ZipFile(lt_path, "r") as z:
        idx = 0
        while True:
            key = f"archive/data/{idx}"
            try:
                raw = z.read(key)
            except KeyError:
                break
            tensors.append(np.frombuffer(raw, dtype=np.float32).copy())
            idx += 1
    if not tensors:
        raise ValueError(f"No tensor data found in {lt_path}")
    return tensors


def _build_seq_from_lt(
    tensors: List[np.ndarray],
    add_output_layer: bool = True,
) -> Tuple[nn.Sequential, int, int]:
    """
    Reconstruct GigaLearnCPP's nn.Sequential (Linear -> [LayerNorm] -> ReLU)* -> [Linear]
    directly from the ordered float32 tensor list in a .lt archive.
    """
    layers: List[nn.Module] = []
    i = 0
    n = len(tensors)
    in_dim: Optional[int] = None
    last_dim: Optional[int] = None

    while i < n:
        w = tensors[i]
        b = tensors[i + 1]
        out_dim = int(b.size)
        if w.size % out_dim != 0:
            raise ValueError(f"Tensor {i} size {w.size} not divisible by bias size {out_dim}")
        cur_in = int(w.size // out_dim)
        if in_dim is None:
            in_dim = cur_in

        lin = nn.Linear(cur_in, out_dim)
        lin.weight.data.copy_(torch.from_numpy(w.reshape(out_dim, cur_in)))
        lin.bias.data.copy_(torch.from_numpy(b))
        layers.append(lin)
        last_dim = out_dim
        i += 2

        is_final_output = add_output_layer and (i == n)
        if is_final_output:
            break

        # Detect optional LayerNorm: next two 1D tensors both of size out_dim
        if i + 1 < n and tensors[i].size == out_dim and tensors[i + 1].size == out_dim:
            # Check if remaining tensors after i+2 still start with a weight matrix
            if i + 2 < n and (tensors[i + 2].size % max(1, tensors[i + 3].size if i + 3 < n else 1) == 0):
                ln = nn.LayerNorm(out_dim)
                ln.weight.data.copy_(torch.from_numpy(tensors[i]))
                ln.bias.data.copy_(torch.from_numpy(tensors[i + 1]))
                layers.append(ln)
                i += 2
            elif not add_output_layer and i + 2 == n:
                ln = nn.LayerNorm(out_dim)
                ln.weight.data.copy_(torch.from_numpy(tensors[i]))
                ln.bias.data.copy_(torch.from_numpy(tensors[i + 1]))
                layers.append(ln)
                i += 2

        layers.append(nn.ReLU())

    assert in_dim is not None and last_dim is not None
    return nn.Sequential(*layers), in_dim, last_dim


class GigaLearnPolicyRunner:
    """Loads a GigaLearnCPP checkpoint folder (POLICY.lt + optional SHARED_HEAD.lt) for RLBot v5."""

    def __init__(
        self,
        ckpt_dir: Path,
        device: str = "cpu",
        deterministic: bool = True,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.device = device
        self.deterministic = deterministic

        self.shared_head: Optional[nn.Sequential] = None
        shared_path = self.ckpt_dir / "SHARED_HEAD.lt"
        if shared_path.exists():
            sh_tensors = _read_lt_tensors(shared_path)
            self.shared_head, sh_in, _ = _build_seq_from_lt(sh_tensors, add_output_layer=False)
            self.shared_head.to(device).eval()
        else:
            sh_in = None

        policy_path = self.ckpt_dir / "POLICY.lt"
        pol_tensors = _read_lt_tensors(policy_path)
        self.policy, pol_in, self.n_actions = _build_seq_from_lt(pol_tensors, add_output_layer=True)
        self.policy.to(device).eval()
        self.obs_dim = sh_in if sh_in is not None else pol_in

        self.lookup_table, self.action_masks = get_rlgc_lookup_table()

        self.obs_mean: Optional[np.ndarray] = None
        self.obs_std: Optional[np.ndarray] = None
        stats_path = self.ckpt_dir / "RUNNING_STATS.json"
        if stats_path.exists():
            try:
                rs = json.loads(stats_path.read_text(encoding="utf-8"))
                obs_stat = rs.get("obs_stat")
                if isinstance(obs_stat, dict) and "mean" in obs_stat and "var" in obs_stat:
                    self.obs_mean = np.asarray(obs_stat["mean"], dtype=np.float32)
                    self.obs_std = np.sqrt(np.asarray(obs_stat["var"], dtype=np.float32) + 1e-8)
            except Exception:
                pass

    @torch.no_grad()
    def act(self, obs: np.ndarray, action_mask: Optional[np.ndarray] = None) -> int:
        arr = np.asarray(obs, dtype=np.float32)
        if self.obs_mean is not None and self.obs_std is not None and arr.shape == self.obs_mean.shape:
            arr = np.clip((arr - self.obs_mean) / self.obs_std, -10.0, 10.0)
        x = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        if self.shared_head is not None:
            x = self.shared_head(x)
        logits = self.policy(x).squeeze(0)
        if action_mask is not None and len(action_mask) == logits.shape[0]:
            mask_t = torch.from_numpy(np.asarray(action_mask, dtype=bool)).to(self.device)
            if mask_t.any():
                logits = logits.masked_fill(~mask_t, -1e9)
        if self.deterministic:
            return int(torch.argmax(logits).item())
        probs = torch.softmax(logits, dim=-1)
        return int(torch.multinomial(probs, 1).item())
