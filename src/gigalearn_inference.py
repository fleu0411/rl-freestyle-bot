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




# ---------------------------------------------------------------------------
# Nexto (EARLPerceiver + ControlsPredictorDot) exact 1:1 Python inference
# ---------------------------------------------------------------------------

def build_nexto_obs(
    agent_id: Any,
    state: GameState,
    prev_action: Optional[np.ndarray] = None,
    lim_players: int = 2,
) -> np.ndarray:
    """
    Exact 1:1 port of NextoObsBuilder (nexto_obs.py / cpp/src/NextoObs.h).
    Returns flat float32 array [q (32), kv (n_entities * 24), mask (n_entities)].
    For 1v1 (lim_players=2): n_entities=37, total length=957.
    """
    player = state.cars[agent_id]
    inv = int(player.team_num) == common_values.ORANGE_TEAM
    xy_sign = -1.0 if inv else 1.0

    n_boosts = len(common_values.BOOST_LOCATIONS)
    n_entities = lim_players + 1 + n_boosts
    q = np.zeros(32, dtype=np.float32)
    kv = np.zeros((n_entities, 24), dtype=np.float32)
    mask = np.zeros(n_entities, dtype=np.float32)

    inv_pos = np.float32(1.0 / 2300.0)
    inv_vel = np.float32(1.0 / 2300.0)
    inv_ang = np.float32(1.0 / 5.5)

    car_items = list(state.cars.items())[:lim_players]
    self_slot = 0
    for i, (cid, car) in enumerate(car_items):
        is_self = (cid == agent_id)
        if is_self:
            self_slot = i
        same_team = (int(car.team_num) == int(player.team_num))
        kv[i, 0] = 1.0 if is_self else 0.0
        kv[i, 1] = 1.0 if same_team else 0.0
        kv[i, 2] = 0.0 if same_team else 1.0

        pos = np.asarray(car.physics.position, dtype=np.float32)
        vel = np.asarray(car.physics.linear_velocity, dtype=np.float32)
        ang = np.asarray(car.physics.angular_velocity, dtype=np.float32)
        fwd = np.asarray(car.physics.forward, dtype=np.float32)
        up = np.asarray(car.physics.up, dtype=np.float32)

        kv[i, 5:8] = [pos[0] * xy_sign * inv_pos, pos[1] * xy_sign * inv_pos, pos[2] * inv_pos]
        kv[i, 8:11] = [vel[0] * xy_sign * inv_vel, vel[1] * xy_sign * inv_vel, vel[2] * inv_vel]
        kv[i, 11:14] = [fwd[0] * xy_sign, fwd[1] * xy_sign, fwd[2]]
        kv[i, 14:17] = [up[0] * xy_sign, up[1] * xy_sign, up[2]]
        kv[i, 17:20] = [ang[0] * xy_sign * inv_ang, ang[1] * xy_sign * inv_ang, ang[2] * inv_ang]
        kv[i, 20] = float(car.boost_amount) / 100.0
        kv[i, 21] = 1.0 if bool(car.is_demoed) else 0.0
        kv[i, 22] = 1.0 if bool(car.on_ground) else 0.0
        kv[i, 23] = 1.0 if bool(car.on_ground or car.has_flip or car.can_flip) else 0.0

    for i in range(len(car_items), lim_players):
        mask[i] = -1e9

    # Ball
    bpos = np.asarray(state.ball.position, dtype=np.float32)
    bvel = np.asarray(state.ball.linear_velocity, dtype=np.float32)
    bang = np.asarray(state.ball.angular_velocity, dtype=np.float32)
    kv[lim_players, 3] = 1.0
    kv[lim_players, 5:8] = [bpos[0] * xy_sign * inv_pos, bpos[1] * xy_sign * inv_pos, bpos[2] * inv_pos]
    kv[lim_players, 8:11] = [bvel[0] * xy_sign * inv_vel, bvel[1] * xy_sign * inv_vel, bvel[2] * inv_vel]
    kv[lim_players, 17:20] = [bang[0] * xy_sign * inv_ang, bang[1] * xy_sign * inv_ang, bang[2] * inv_ang]

    # Boost pads
    timers = np.asarray(state.boost_pad_timers, dtype=np.float32)
    for k, loc in enumerate(common_values.BOOST_LOCATIONS):
        row = lim_players + 1 + k
        kv[row, 4] = 1.0
        kv[row, 5:8] = [loc[0] * xy_sign * inv_pos, loc[1] * xy_sign * inv_pos, loc[2] * inv_pos]
        kv[row, 20] = 1.0 if loc[2] > 72.0 else 0.12
        kv[row, 21] = 1.0 if (k < len(timers) and timers[k] <= 0.0) else 0.0

    # Query q from self's absolute row before convert_to_relative
    q[:24] = kv[self_slot]
    if prev_action is not None:
        pa = np.asarray(prev_action, dtype=np.float32).flatten()
        q[24 : 24 + min(8, len(pa))] = pa[:8]

    # convert_to_relative(q, kv)
    kv[:, 5:8] -= q[5:8]
    theta = float(np.arctan2(q[11], q[12]))
    ct = np.float32(np.cos(theta))
    st = np.float32(np.sin(theta))
    for base in range(5, 20, 3):
        xs = kv[:, base].copy()
        ys = kv[:, base + 1].copy()
        kv[:, base] = ct * xs - st * ys
        kv[:, base + 1] = st * xs + ct * ys

    return np.concatenate([q, kv.reshape(-1), mask], axis=0).astype(np.float32)


class _NextoEARLBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.in_proj_weight = nn.Parameter(torch.empty(384, 128))
        self.in_proj_bias = nn.Parameter(torch.zeros(384))
        self.out_proj = nn.Linear(128, 128)
        self.linear1 = nn.Linear(128, 512)
        self.linear2 = nn.Linear(512, 128)
        self.norm1 = nn.LayerNorm(128)
        self.norm2 = nn.LayerNorm(128)
        self.norm3 = nn.LayerNorm(128)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        qn = self.norm1(q_in)
        kvn = self.norm2(kv_in)
        B, T, E = qn.shape
        S = kvn.shape[1]
        H = 4
        D = E // H

        wq, wk, wv = self.in_proj_weight.chunk(3, dim=0)
        bq, bk, bv = self.in_proj_bias.chunk(3, dim=0)
        q = torch.nn.functional.linear(qn, wq, bq)
        k = torch.nn.functional.linear(kvn, wk, bk)
        v = torch.nn.functional.linear(kvn, wv, bv)

        q = q.transpose(0, 1).contiguous().view(T, B * H, D).transpose(0, 1)
        k = k.transpose(0, 1).contiguous().view(S, B * H, D).transpose(0, 1)
        v = v.transpose(0, 1).contiguous().view(S, B * H, D).transpose(0, 1)

        attn = torch.bmm(q / (D ** 0.5), k.transpose(-2, -1))
        attn = attn + mask.view(B, 1, 1, S).expand(B, H, T, S).reshape(B * H, T, S)
        attn_probs = torch.softmax(attn, dim=-1)
        attn_out = torch.bmm(attn_probs, v)
        attn_out = attn_out.transpose(0, 1).contiguous().view(T, B, E).transpose(0, 1)
        attn_out = self.out_proj(attn_out)

        x = q_in + attn_out
        ff = self.linear2(torch.relu(self.linear1(self.norm3(x))))
        return x + ff


class NextoPolicyPyTorch(nn.Module):
    """Pure PyTorch 2.x reconstruction of NextoPolicyModel from C++ POLICY.lt (no torch.jit.load needed)."""

    def __init__(self, n_entities: int = 37, extra_blocks: int = 0, extra_mlp_width: int = 0) -> None:
        super().__init__()
        self.n_entities = n_entities
        self.extra_blocks_count = max(0, int(extra_blocks))
        self.extra_mlp_width = max(0, int(extra_mlp_width))
        self.register_buffer("actions_table", torch.zeros(90, 8))
        self.q_lin0 = nn.Linear(32, 128)
        self.q_lin2 = nn.Linear(128, 128)
        self.kv_lin0 = nn.Linear(24, 128)
        self.kv_lin2 = nn.Linear(128, 128)
        self.block0 = _NextoEARLBlock()
        self.block1 = _NextoEARLBlock()
        self.out_net0 = nn.Linear(8, 32)
        self.out_net2 = nn.Linear(32, 32)
        self.out_net4 = nn.Linear(32, 32)
        self.emb_convertor = nn.Linear(128, 32)
        self.extra_blocks = nn.ModuleList([_NextoEARLBlock() for _ in range(self.extra_blocks_count)])
        if self.extra_mlp_width > 0:
            self.extra_mlp_norm: Optional[nn.LayerNorm] = nn.LayerNorm(128)
            self.extra_mlp_lin1: Optional[nn.Linear] = nn.Linear(128, self.extra_mlp_width)
            self.extra_mlp_lin2: Optional[nn.Linear] = nn.Linear(self.extra_mlp_width, 128)
        else:
            self.extra_mlp_norm = None
            self.extra_mlp_lin1 = None
            self.extra_mlp_lin2 = None

    def load_from_lt_tensors(self, tensors: List[np.ndarray]) -> None:
        expected = 45 + self.extra_blocks_count * 14 + (6 if self.extra_mlp_width > 0 else 0)
        if len(tensors) != expected:
            raise ValueError(f"Expected {expected} tensors in Nexto POLICY.lt, got {len(tensors)}")
        idx = 0

        def take(shape: Tuple[int, ...]) -> torch.Tensor:
            nonlocal idx
            t = torch.from_numpy(tensors[idx].reshape(shape))
            idx += 1
            return t

        self.actions_table.copy_(take((90, 8)))
        self.q_lin0.weight.data.copy_(take((128, 32)))
        self.q_lin0.bias.data.copy_(take((128,)))
        self.q_lin2.weight.data.copy_(take((128, 128)))
        self.q_lin2.bias.data.copy_(take((128,)))
        self.kv_lin0.weight.data.copy_(take((128, 24)))
        self.kv_lin0.bias.data.copy_(take((128,)))
        self.kv_lin2.weight.data.copy_(take((128, 128)))
        self.kv_lin2.bias.data.copy_(take((128,)))

        for blk in (self.block0, self.block1):
            blk.in_proj_weight.data.copy_(take((384, 128)))
            blk.in_proj_bias.data.copy_(take((384,)))
            blk.out_proj.weight.data.copy_(take((128, 128)))
            blk.out_proj.bias.data.copy_(take((128,)))
            blk.linear1.weight.data.copy_(take((512, 128)))
            blk.linear1.bias.data.copy_(take((512,)))
            blk.linear2.weight.data.copy_(take((128, 512)))
            blk.linear2.bias.data.copy_(take((128,)))
            blk.norm1.weight.data.copy_(take((128,)))
            blk.norm1.bias.data.copy_(take((128,)))
            blk.norm2.weight.data.copy_(take((128,)))
            blk.norm2.bias.data.copy_(take((128,)))
            blk.norm3.weight.data.copy_(take((128,)))
            blk.norm3.bias.data.copy_(take((128,)))

        self.out_net0.weight.data.copy_(take((32, 8)))
        self.out_net0.bias.data.copy_(take((32,)))
        self.out_net2.weight.data.copy_(take((32, 32)))
        self.out_net2.bias.data.copy_(take((32,)))
        self.out_net4.weight.data.copy_(take((32, 32)))
        self.out_net4.bias.data.copy_(take((32,)))
        self.emb_convertor.weight.data.copy_(take((32, 128)))
        self.emb_convertor.bias.data.copy_(take((32,)))

        for blk in self.extra_blocks:
            blk.in_proj_weight.data.copy_(take((384, 128)))
            blk.in_proj_bias.data.copy_(take((384,)))
            blk.out_proj.weight.data.copy_(take((128, 128)))
            blk.out_proj.bias.data.copy_(take((128,)))
            blk.linear1.weight.data.copy_(take((512, 128)))
            blk.linear1.bias.data.copy_(take((512,)))
            blk.linear2.weight.data.copy_(take((128, 512)))
            blk.linear2.bias.data.copy_(take((128,)))
            blk.norm1.weight.data.copy_(take((128,)))
            blk.norm1.bias.data.copy_(take((128,)))
            blk.norm2.weight.data.copy_(take((128,)))
            blk.norm2.bias.data.copy_(take((128,)))
            blk.norm3.weight.data.copy_(take((128,)))
            blk.norm3.bias.data.copy_(take((128,)))

        if self.extra_mlp_width > 0:
            assert self.extra_mlp_norm is not None and self.extra_mlp_lin1 is not None and self.extra_mlp_lin2 is not None
            self.extra_mlp_norm.weight.data.copy_(take((128,)))
            self.extra_mlp_norm.bias.data.copy_(take((128,)))
            self.extra_mlp_lin1.weight.data.copy_(take((self.extra_mlp_width, 128)))
            self.extra_mlp_lin1.bias.data.copy_(take((self.extra_mlp_width,)))
            self.extra_mlp_lin2.weight.data.copy_(take((128, self.extra_mlp_width)))
            self.extra_mlp_lin2.bias.data.copy_(take((128,)))

    def forward(self, flat_obs: torch.Tensor) -> torch.Tensor:
        B = flat_obs.shape[0]
        q = flat_obs[:, :32].unsqueeze(1)
        kv = flat_obs[:, 32 : 32 + self.n_entities * 24].view(B, self.n_entities, 24)
        mask = flat_obs[:, 32 + self.n_entities * 24 : 32 + self.n_entities * 24 + self.n_entities]

        q_emb = torch.relu(self.q_lin2(torch.relu(self.q_lin0(q))))
        kv_emb = torch.relu(self.kv_lin2(torch.relu(self.kv_lin0(kv))))

        x = self.block0(q_emb, kv_emb, mask)
        x = self.block1(x, kv_emb, mask)
        for blk in self.extra_blocks:
            x = blk(x, kv_emb, mask)
        x = torch.relu(x)
        if self.extra_mlp_width > 0:
            assert self.extra_mlp_norm is not None and self.extra_mlp_lin1 is not None and self.extra_mlp_lin2 is not None
            x = x + self.extra_mlp_lin2(torch.relu(self.extra_mlp_lin1(self.extra_mlp_norm(x))))

        player_emb = self.emb_convertor(x).squeeze(1)
        act_emb = torch.relu(self.out_net4(torch.relu(self.out_net2(torch.relu(self.out_net0(self.actions_table))))))
        return torch.matmul(player_emb, act_emb.transpose(0, 1))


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

        self.obs_mode: str = "default"
        self.action_masking: bool = True
        self.n_entities: int = 37
        self.lim_players: int = 2
        self.shared_head: Optional[nn.Sequential] = None

        policy_path = self.ckpt_dir / "POLICY.lt"
        pol_tensors = _read_lt_tensors(policy_path)
        nexto_meta_path = self.ckpt_dir / "NEXTO_META.json"
        is_nexto = nexto_meta_path.exists() or (len(pol_tensors) == 45 and pol_tensors[0].size == 720 and pol_tensors[1].size == 4096)

        if is_nexto:
            meta: Dict[str, Any] = {}
            if nexto_meta_path.exists():
                try:
                    meta = json.loads(nexto_meta_path.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            self.obs_mode = "nexto"
            self.action_masking = bool(meta.get("action_masking", False))
            self.n_entities = int(meta.get("n_entities", 37))
            self.lim_players = max(1, self.n_entities - 1 - len(common_values.BOOST_LOCATIONS))
            self.n_actions = int(meta.get("num_actions", 90))
            self.obs_dim = int(meta.get("obs_size", 32 + self.n_entities * 24 + self.n_entities))
            extra_blocks = int(meta.get("extra_blocks", 0))
            extra_mlp_width = int(meta.get("extra_mlp_width", 0))
            nexto_mod = NextoPolicyPyTorch(
                n_entities=self.n_entities,
                extra_blocks=extra_blocks,
                extra_mlp_width=extra_mlp_width,
            )
            nexto_mod.load_from_lt_tensors(pol_tensors)
            self.policy = nexto_mod.to(device).eval()
        else:
            shared_path = self.ckpt_dir / "SHARED_HEAD.lt"
            if shared_path.exists():
                sh_tensors = _read_lt_tensors(shared_path)
                self.shared_head, sh_in, _ = _build_seq_from_lt(sh_tensors, add_output_layer=False)
                self.shared_head.to(device).eval()
            else:
                sh_in = None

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
