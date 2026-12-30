"""G1-D motion-tracking environment, laid out like the G1's ``gencoord_env_cfg``.

G1-D specifics (from SuperMimic-Reproduced, g1d):
  * action: 19-d, 16 joint position offsets (G1 action scales) + (vx, wz, vz) =
    MAX * tanh(a) for the chassis (heading frame) and the column, on velocity
    drives. ``Dynamics.proc`` applies the same tanh (``tanh_mask``);
  * state: the GenCoord full state with ``AGV_link`` as the root and the joints
    ``[column, 16 upper]`` (the two lift slides summed), read from the joints so
    it is not a substep stale;
  * proprio: GenCoord's terms on the 17 state joints, the column with its bias,
    and the tanh-saturated previous action;
  * reward and failure rules on the forward kinematics of that state, the same
    functions the world model uses; failure = training termination
    (``FAILURE_RULE_PRESETS``): ``soft``, every tracked body 25 cm off its reference
    in the world, or ``strict``, chassis world xy 10 cm, upper bodies re-anchored at
    the chassis 25 cm and the column top height 10 cm;
  * reset noise: AGV xy and yaw only, speed along the heading (differential
    drive), joints and column +-0.1.
"""

from __future__ import annotations

import copy
import json
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base_mdp
from mjlab.envs.mdp import dr
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.event_manager import (
  EventTermCfg,
  RecomputeLevel,
  requires_model_fields,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.tracking import mdp as track_mdp
from mjlab.tasks.tracking.mdp import commands as commands_module
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_mul,
  sample_uniform,
)
from mjlab.viewer import ViewerConfig

from supermimic.g1d import constants as C
from supermimic.g1d.kinematics import G1DForwardKinematics
from supermimic.g1d.robot import (
  COLLISION_GEOMS,
  SELF_COLLISION,
  default_state_q,
  get_g1d_robot_cfg,
  lift_carries_its_load,
  stiff_drive_params,
  upper_action_scale,
)
from supermimic.representations import (
  assemble_anchor_window,
  motion_anchor_window,
  motion_goal_window,
)
from supermimic.utils import distributed
from supermimic.utils.helpers import rotation_error_magnitude
from supermimic.utils.tracking_reward import _reanchor_targets

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from supermimic.mimicnow.failure_sampler import FailureSampler


# ---------------------------------------------------------------------------
# Shared math (simulator and world model)
# ---------------------------------------------------------------------------


def effective_action(action: torch.Tensor) -> torch.Tensor:
  """Policy output as the plant acts on it: the 16 joint offsets as given, the
  chassis / column speeds tanh-saturated (before their MAX)."""
  return torch.cat(
    [action[..., : C.NUM_UPPER], torch.tanh(action[..., C.NUM_UPPER :])], -1
  )


def yaw_quat_from_angle(yaw: torch.Tensor) -> torch.Tensor:
  half = 0.5 * yaw
  zero = torch.zeros_like(half)
  return torch.stack([half.cos(), zero, zero, half.sin()], dim=-1)


def heading_yaw(quat: torch.Tensor) -> torch.Tensor:
  w, x, y, z = quat.unbind(-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def yaw_link_height(
  torso_pos: torch.Tensor, torso_quat: torch.Tensor, offset_xz: tuple[float, float]
) -> torch.Tensor:
  """World height of the Yaw_Link origin (the column top, on the waist-pitch axis)
  from the torso_link pose.

  The chassis only turns about z and the waist yaw turns the torso about its own
  z, so with the waist pitch p and the torso_link origin (o_x, ., o_z) in the
  Yaw_Link frame: z_yaw = z_torso + sin(p) o_x - cos(p) o_z, with cos(p) = R[2,2]
  and |sin(p)| = |R[2,0:2]|. The sign of sin(p) is taken positive (the pitch range
  is [-0.044, 2.36] rad), which costs at most 0.2 mm. Works for robot and
  reference alike (no joint angles needed).
  """
  w, x, y, z = torso_quat.unbind(-1)
  r20, r21, r22 = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
  sin_p = torch.sqrt(r20 * r20 + r21 * r21 + 1e-12)
  return torso_pos[..., 2] + sin_p * offset_xz[0] - r22 * offset_xz[1]


def torso_offset_xz(mj_model) -> tuple[float, float]:
  """The torso_link origin in the Yaw_Link frame (x, z)."""
  for b in range(mj_model.nbody):
    if mj_model.body(b).name.split("/")[-1] == "torso_link":
      pos = mj_model.body_pos[b]
      return float(pos[0]), float(pos[2])
  raise KeyError("torso_link")


def _reanchored_pos(
  ref_pos: torch.Tensor,
  ref_quat: torch.Tensor,
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
) -> torch.Tensor:
  """The reference body positions re-anchored at the robot root (xy + yaw), as the
  reward re-anchors them."""
  zero = torch.zeros_like(ref_pos)
  aux = torch.cat([root_pos, root_quat], dim=-1)
  return _reanchor_targets(ref_pos, ref_quat, zero, zero, aux)[0]


def failure_errors(
  root_pos: torch.Tensor,
  body_pos: torch.Tensor,
  body_quat: torch.Tensor,
  root_quat: torch.Tensor,
  ref_pos: torch.Tensor,
  ref_quat: torch.Tensor,
  offset_xz: tuple[float, float],
  world_upper: bool = False,
) -> torch.Tensor:
  """``(..., 3)`` errors of the failure rules: chassis world xy distance, largest
  upper-body distance to its reference re-anchored at the chassis (xy + yaw), or
  in the world frame with ``world_upper``, column top (Yaw_Link) height
  difference. Bodies are ``C.TRACKED_BODIES``."""
  chassis = (ref_pos[..., 0, :2] - root_pos[..., :2]).norm(dim=-1)
  tgt_pos = (
    ref_pos if world_upper else _reanchored_pos(ref_pos, ref_quat, root_pos, root_quat)
  )
  upper = (tgt_pos[..., 1:, :] - body_pos[..., 1:, :]).norm(dim=-1).amax(-1)
  t = C.TRACKED_BODIES.index("torso_link")
  column = (
    yaw_link_height(body_pos[..., t, :], body_quat[..., t, :], offset_xz)
    - yaw_link_height(ref_pos[..., t, :], ref_quat[..., t, :], offset_xz)
  ).abs()
  return torch.stack([chassis, upper, column], dim=-1)


FAILURE_RULES = ("chassis_xy", "upper_body", "column")


@dataclass(frozen=True)
class FailureRule:
  """Thresholds (m) of ``FAILURE_RULES``, 0 leaving a rule out, and the frame of the
  upper-body rule: the world (``world_upper``) or the reference re-anchored at the
  robot's chassis."""

  chassis_xy: float
  upper_body: float
  column: float
  world_upper: bool

  def thresholds(self) -> tuple[float, float, float]:
    return self.chassis_xy, self.upper_body, self.column


FAILURE_RULE_PRESETS = {
  # Every tracked body, the chassis too, 25 cm off its reference in the world frame,
  # as ScaleBFM measures them (it ends at 0.5 m); no column rule, as ScaleBFM.
  "soft": FailureRule(0.25, C.UPPER_THRESHOLD, 0.0, world_upper=True),
  # The G1's rules carried over: the chassis 10 cm off in the world, the upper body
  # 25 cm off its reference re-anchored at the chassis, the column top 10 cm.
  "strict": FailureRule(
    C.CHASSIS_THRESHOLD, C.UPPER_THRESHOLD, C.COLUMN_THRESHOLD, world_upper=False
  ),
}


# ---------------------------------------------------------------------------
# Joint layout
# ---------------------------------------------------------------------------


class G1DJointMap:
  """Column indices of the G1-D joints in the entity's joint arrays."""

  def __init__(self, joint_names: tuple[str, ...] | list[str]):
    names = list(joint_names)
    self.base = [names.index(n) for n in C.BASE_JOINTS]
    self.lift = [names.index(n) for n in C.LIFT_JOINTS]
    self.upper = [names.index(n) for n in C.UPPER_JOINTS]
    self.num_joints = len(names)

  def state_joints(self, x: torch.Tensor) -> torch.Tensor:
    """``[column, 16 upper]`` from per-entity joint values (lift slides summed)."""
    return torch.cat([x[..., self.lift].sum(-1, keepdim=True), x[..., self.upper]], -1)


def state_soft_limits(robot, factor: float = 0.9) -> torch.Tensor:
  """(17, 2) soft limits of the state joints: the column range, then mjlab's soft
  limits of the upper joints."""
  jm = G1DJointMap(robot.joint_names)
  lo, hi = C.COLUMN_LIMIT
  mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
  limits = robot.data.soft_joint_pos_limits[0]
  column = limits.new_tensor([[mid - factor * half, mid + factor * half]])
  return torch.cat([column, limits[jm.upper]], 0).float()


# ---------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------


class G1DAction(ActionTerm):
  """19-d action ``[16 joint position offsets, vx, wz, vz]``.

  ``proc = f(a) * scale + offset`` with ``f`` = tanh on ``tanh_mask`` (the chassis
  and column speeds); ``scale``, ``_offset`` and ``tanh_mask`` are what
  ``Dynamics.proc`` reads. The joint targets subtract the encoder bias, as mjlab's
  ``JointPositionAction``.

  ``cfg.stiff_chassis``: the (vx, wz) command passes a first-order filter (TAU) and
  stiff, traction-limited chassis drives hold the filtered speed, so the upper body
  cannot push the chassis around; otherwise the drives themselves are the TAU lag.

  ``cfg.body_sysid`` (the real robot's, ``constants.SYSID_*``; with the stiff drives
  and the robot's sysid actuators, ``use_body_sysid``): each control step the (vx,
  wz) command goes through a dead time, a gain, an accel / decel limit and a lag, as
  the platform steps main's ``AxisResponseSim``; the column command is a height,
  rate limited and kept near the measured height, held by stiff position drives. The
  dead time keeps the last ``CMD_HISTORY`` commands (``cmd_history``), which the world
  model reads. Reset fills the response with the chassis's start speed, as if the
  robot had been commanded that speed all along.
  """

  CMD_HISTORY = round(C.SYSID_DELAY[0] / 0.02) + C.SYSID_DELAY_JITTER
  # The action entries the dead time holds back: vx, wz.
  CMD_DIMS = (C.NUM_UPPER, C.NUM_UPPER + 1)

  cfg: G1DActionCfg

  def __init__(self, cfg: G1DActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.jm = G1DJointMap(self._entity.joint_names)
    dev = self.device
    self.upper_ids = torch.tensor(self.jm.upper, device=dev)
    self.base_ids = torch.tensor(self.jm.base, device=dev)
    self.lift_ids = torch.tensor(self.jm.lift, device=dev)
    half = 0.5 * (C.COLUMN_LIMIT[1] - C.COLUMN_LIMIT[0])
    column_scale, column_offset = (
      (half, C.COLUMN_LIMIT[0] + half) if cfg.body_sysid else (C.VZ_MAX, 0.0)
    )
    self.scale = torch.tensor(
      [*upper_action_scale(), C.VX_MAX, C.WZ_MAX, column_scale], device=dev
    )
    self._offset = torch.tensor(
      [*default_state_q()[1:], 0.0, 0.0, column_offset], device=dev
    )
    self.tanh_mask = torch.arange(C.ACT_DIM, device=dev) >= C.NUM_UPPER
    self._raw = torch.zeros(self.num_envs, C.ACT_DIM, device=dev)
    self._upper_target = torch.zeros(self.num_envs, C.NUM_UPPER, device=dev)
    self._base_vel = torch.zeros(self.num_envs, 3, device=dev)
    self._lift_vel = torch.zeros(self.num_envs, 2, device=dev)
    self.plant = {"chassis": "stiff" if cfg.stiff_chassis else "soft"}
    if cfg.body_sysid:
      if not cfg.stiff_chassis:
        raise ValueError("body_sysid drives the stiff chassis (stiff_chassis)")
      self.plant = {"chassis": "sysid", "lift": "height", "waist": "sysid"}
      if "chassis_response" in env.cfg.events:
        self.plant["chassis_response"] = "random"
      self._step_dt = env.step_dt
      n, K = self.num_envs, self.CMD_HISTORY
      nominal = [round(d / env.step_dt) for d in C.SYSID_DELAY]
      if max(nominal) + C.SYSID_DELAY_JITTER > K:
        raise ValueError(f"control step {env.step_dt} s: dead times {nominal} past {K}")
      self.nominal_delay = torch.tensor(nominal, device=dev)
      self.delay = self.nominal_delay.repeat(n, 1)  # control steps, (vx, wz)
      self.nominal_accel = torch.tensor(C.SYSID_ACCEL, device=dev)
      self.nominal_decel = torch.tensor(C.SYSID_DECEL, device=dev)
      self.accel = self.nominal_accel.repeat(n, 1)
      self.decel = self.nominal_decel.repeat(n, 1)
      self._gain = torch.tensor(C.SYSID_GAIN, device=dev)
      self._lag = (
        1.0 - math.exp(-env.step_dt / C.SYSID_TAU)
        if cfg.chassis_exact_lag
        else min(1.0, env.step_dt / C.SYSID_TAU)
      )
      if cfg.chassis_exact_lag:
        self.plant["chassis_lag"] = "exact"
      self._cmd_history = torch.zeros(n, K, 2, device=dev)
      self._slewed = torch.zeros(n, 2, device=dev)
      self._lift_target = torch.zeros(n, device=dev)
    elif cfg.chassis_exact_lag:
      raise ValueError("chassis_exact_lag is the body sysid's lag (body_sysid)")
    if cfg.waist_vel_limit > 0:
      self.waist_ids = self.upper_ids[:2]  # Yaw_Joint (pitch), torso_Joint (yaw)
      self.plant["waist_vel_limit"] = cfg.waist_vel_limit
    # The rest of what the actor trains on, for evaluation to rebuild (apply_plant).
    if SELF_COLLISION in env.cfg.scene.entities[cfg.entity_name].collisions:
      self.plant["self_collision"] = True
    if "odometry_delay" in env.cfg.events:
      self.plant["odometry_delay"] = list(
        env.cfg.events["odometry_delay"].params["steps"]
      )
    if cfg.stiff_chassis:
      self._stiffen_chassis_drives()
      self._alpha = 1.0 - math.exp(-env.physics_dt / C.TAU)
      self._cmd_vel = torch.zeros(self.num_envs, 2, device=dev)
      self._filt_vel = torch.zeros(self.num_envs, 2, device=dev)
      # A reset writes the start velocity after this term resets: restart the
      # filter from the chassis speed at the next step.
      self._restart = torch.ones(self.num_envs, dtype=torch.bool, device=dev)

  def _stiffen_chassis_drives(self) -> None:
    """Chassis velocity gains over STIFF_LOOP_TAU and traction force limits, in the
    compiled model and every world (no event randomizes these actuators)."""
    sim = self._env.sim
    p = stiff_drive_params()
    gains = (p["kv_xy"], p["kv_xy"], p["kv_yaw"])
    limits = (C.CHASSIS_FORCE_LIMIT, C.CHASSIS_FORCE_LIMIT, C.CHASSIS_TORQUE_LIMIT)

    def world_rows(field: str):
      # A field nothing expanded is one row shared by every world.
      return slice(None) if field in sim.expanded_fields else 0

    for joint, kv, limit in zip(C.BASE_JOINTS, gains, limits, strict=True):
      i = sim.mj_model.actuator(f"{self.cfg.entity_name}/{joint}").id
      sim.mj_model.actuator_gainprm[i, 0] = kv
      sim.mj_model.actuator_biasprm[i, 2] = -kv
      sim.mj_model.actuator_forcerange[i] = (-limit, limit)
      sim.model.actuator_gainprm[world_rows("actuator_gainprm"), i, 0] = kv
      sim.model.actuator_biasprm[world_rows("actuator_biasprm"), i, 2] = -kv
      w = world_rows("actuator_forcerange")
      sim.model.actuator_forcerange[w, i, 0] = -limit
      sim.model.actuator_forcerange[w, i, 1] = limit

  def _chassis_speed(self) -> torch.Tensor:
    """(forward speed along the heading, yaw rate) of the chassis."""
    q, v = self._entity.data.joint_pos, self._entity.data.joint_vel
    yaw = q[:, self.jm.base[2]]
    fwd = v[:, self.jm.base[0]] * yaw.cos() + v[:, self.jm.base[1]] * yaw.sin()
    return torch.stack([fwd, v[:, self.jm.base[2]]], -1)

  def _restart_response(self) -> None:
    """Fill the body sysid's state of the envs reset since the last step from their
    start state: every past command the chassis speed over the gain, the column
    target its height."""
    new = self._restart.unsqueeze(-1)
    speed = self._chassis_speed()
    self._filt_vel = torch.where(new, speed, self._filt_vel)
    self._slewed = torch.where(new, speed, self._slewed)
    past = (speed / self._gain).unsqueeze(1)
    self._cmd_history = torch.where(new.unsqueeze(1), past, self._cmd_history)
    column = self._entity.data.joint_pos[:, self.lift_ids].sum(-1)
    self._lift_target = torch.where(self._restart, column, self._lift_target)
    self._restart.zero_()

  @property
  def delayed_dims(self) -> tuple[int, ...]:
    """Action entries the plant holds back (``Dynamics``'s ``cmd_dims``)."""
    return self.CMD_DIMS if self.cfg.body_sysid else ()

  @property
  def cmd_history(self) -> torch.Tensor:
    """``(num_envs, CMD_HISTORY, 2)``: the (vx, wz) commands of the last
    ``CMD_HISTORY`` control steps, oldest first, as the dead time holds them before
    this step's command joins."""
    self._restart_response()
    return self._cmd_history

  def randomize_response(
    self, env_ids: torch.Tensor, jitter: int, limit_scale: tuple[float, float]
  ) -> None:
    """Draw ``env_ids``' dead times (nominal +- ``jitter`` control steps) and accel /
    decel limits (nominal times a factor in ``limit_scale``), each independently."""
    n, dev = len(env_ids), self.device
    shift = torch.randint(-jitter, jitter + 1, (n, 2), device=dev)
    self.delay[env_ids] = (self.nominal_delay + shift).clamp(0, self.CMD_HISTORY)
    lo, hi = limit_scale
    for limit, nominal in (
      (self.accel, self.nominal_accel),
      (self.decel, self.nominal_decel),
    ):
      limit[env_ids] = nominal * (lo + (hi - lo) * torch.rand(n, 2, device=dev))

  def _sysid_step(self, vx: torch.Tensor, wz: torch.Tensor, column: torch.Tensor):
    """One control step of the body sysid (main's ``body_targets``)."""
    self._restart_response()
    seq = torch.cat([self._cmd_history, torch.stack([vx, wz], -1).unsqueeze(1)], 1)
    K = self.CMD_HISTORY
    held = seq.gather(1, (K - self.delay).unsqueeze(1)).squeeze(1)
    self._cmd_history = seq[:, 1:]
    u = self._gain * held
    r = self._slewed
    up = (u.abs() > r.abs()) & ((r == 0) | ((u > 0) == (r > 0)))
    step = torch.where(up, self.accel, self.decel) * self._step_dt
    self._slewed = r + (u - r).clamp(-step, step)
    self._filt_vel += self._lag * (self._slewed - self._filt_vel)
    # Column: rate limited toward the command, within the lead of the measured height.
    lo, hi = C.COLUMN_LIMIT
    desired = column.clamp(lo, hi)
    cur = self._lift_target
    max_dh = C.SYSID_LIFT_SPEED * self._step_dt
    nxt = cur + (desired - cur).clamp(-max_dh, max_dh)
    actual = self._entity.data.joint_pos[:, self.lift_ids].sum(-1)
    lead = C.SYSID_LIFT_LEAD
    led = torch.minimum(torch.maximum(nxt, actual - lead), actual + lead)
    nxt = torch.where((desired - cur).abs() > 1e-9, led, nxt)
    self._lift_target = nxt.clamp(lo, hi)

  @property
  def action_dim(self) -> int:
    return C.ACT_DIM

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw[:] = actions
    proc = effective_action(actions) * self.scale + self._offset
    robot = self._entity
    bias = robot.data.encoder_bias[:, self.upper_ids]
    self._upper_target = proc[:, : C.NUM_UPPER] - bias
    vx, wz, vz = proc[:, C.NUM_UPPER :].unbind(-1)
    if self.cfg.body_sysid:
      self._sysid_step(vx, wz, vz)
      return
    self._lift_vel = (0.5 * vz).unsqueeze(-1).expand(-1, 2)
    if self.cfg.stiff_chassis:
      self._cmd_vel = torch.stack([vx, wz], -1)
      self._filt_vel = torch.where(
        self._restart.unsqueeze(-1), self._chassis_speed(), self._filt_vel
      )
      self._restart.zero_()
      return
    # Differential drive: the forward speed is along the heading, never sideways.
    yaw = robot.data.joint_pos[:, self.jm.base[2]]
    self._base_vel = torch.stack([vx * yaw.cos(), vx * yaw.sin(), wz], -1)

  def apply_actions(self) -> None:
    robot = self._entity
    if self.cfg.waist_vel_limit > 0:  # the speed the last physics step left
      lim = self.cfg.waist_vel_limit
      speed = robot.data.joint_vel[:, self.waist_ids]
      robot.write_joint_velocity_to_sim(
        speed.clamp(-lim, lim), joint_ids=self.waist_ids
      )
    if self.cfg.stiff_chassis:  # one filter step per physics step
      if not self.cfg.body_sysid:  # which steps its response per control step
        self._filt_vel += self._alpha * (self._cmd_vel - self._filt_vel)
      fwd, wz = self._filt_vel.unbind(-1)
      yaw = robot.data.joint_pos[:, self.jm.base[2]]
      self._base_vel = torch.stack([fwd * yaw.cos(), fwd * yaw.sin(), wz], -1)
    robot.set_joint_position_target(self._upper_target, joint_ids=self.upper_ids)
    robot.set_joint_velocity_target(self._base_vel, joint_ids=self.base_ids)
    # The lift's gravity feed-forward lives in its actuator.
    if self.cfg.body_sysid:
      slide = (0.5 * self._lift_target).unsqueeze(-1).expand(-1, 2)
      robot.set_joint_position_target(slide, joint_ids=self.lift_ids)
    else:
      robot.set_joint_velocity_target(self._lift_vel, joint_ids=self.lift_ids)

  def plant_state(self) -> torch.Tensor:
    """Per env what the body sysid holds between control steps, one row: the commands in
    the dead time, the chassis's rate-limited and lagged speeds, the column's target."""
    return torch.cat(
      [
        self._cmd_history.flatten(1),
        self._slewed,
        self._filt_vel,
        self._lift_target.unsqueeze(1),
      ],
      1,
    )

  def set_plant_state(
    self, env_ids: torch.Tensor, action: torch.Tensor, state: torch.Tensor
  ) -> None:
    """Resume ``env_ids`` from ``state`` (``plant_state``) after ``action``, instead of
    from their reset state."""
    history, slewed, speed, lift = state.split([2 * self.CMD_HISTORY, 2, 2, 1], 1)
    self._raw[env_ids] = action
    self._cmd_history[env_ids] = history.unflatten(1, (-1, 2))
    self._slewed[env_ids], self._filt_vel[env_ids] = slewed, speed
    self._lift_target[env_ids] = lift.squeeze(1)
    self._restart[env_ids] = False

  def reset(self, env_ids=None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._raw[ids] = 0.0
    if self.cfg.stiff_chassis:
      self._restart[ids] = True


@dataclass(kw_only=True)
class G1DActionCfg(ActionTermCfg):
  stiff_chassis: bool = False
  """Stiff, traction-limited chassis drives behind a TAU command filter (see
  ``G1DAction``); False keeps the soft TAU drives of SuperMimic-Reproduced. The
  checkpoint records it (``run.json`` "plant"), and evaluation follows it. Training
  the G1-D turns it on unless the command line sets it (``apply_g1d_env_defaults``)."""
  body_sysid: bool = False
  """The real robot's chassis response and column height command (see
  ``G1DAction``); set with the robot's sysid drives by ``use_body_sysid``. Recorded in
  the checkpoint's "plant"."""
  chassis_exact_lag: bool = False
  """With ``body_sysid``: step the chassis's first-order lag (``SYSID_TAU``) exactly
  over the control step, 1 - exp(-dt / tau) = 0.632, instead of main's
  ``min(1, dt / tau)``, which at dt = tau is no lag at all. The platform steps main's
  response every physics step (1/300 s), where the lag acts (0.665 per control
  step). Recorded in the checkpoint's "plant"."""
  waist_vel_limit: float = 0.0
  """Clamp both waist joints' speed (rad/s) before every physics step, as the
  platform's PhysX holds main's waist velocity limits (5 rad/s); 0: no limit.
  Recorded in the checkpoint's "plant"."""

  def build(self, env: ManagerBasedRlEnv) -> G1DAction:
    return G1DAction(self, env)


# ---------------------------------------------------------------------------
# Motion command
# ---------------------------------------------------------------------------


class HalfTable:
  """A half-precision motion table read back as float32: indexing casts the rows it
  returns, so readers see the float32 table rounded to half."""

  def __init__(self, table: torch.Tensor, device: str):
    self.data = table.to(device=device, dtype=torch.float16)

  def __getitem__(self, index) -> torch.Tensor:
    return self.data[index].float()

  @property
  def shape(self) -> torch.Size:
    return self.data.shape

  @property
  def device(self) -> torch.device:
    return self.data.device

  @property
  def dtype(self) -> torch.dtype:
    return torch.float32


# Stored at half precision by ``half_precision_motions``; the root positions keep
# float32 (clips run 20 m from the origin, where half precision is ~1 cm coarse).
HALF_FIELDS = (
  "root_quat_w",
  "root_lin_vel_w",
  "root_ang_vel_w",
  "joint_pos",
  "joint_vel",
)


MOTION_FIELDS = (
  "root_pos_w",
  "root_quat_w",
  "root_lin_vel_w",
  "root_ang_vel_w",
  "joint_pos",
  "joint_vel",
)


def shard_clips(motion_ends: np.ndarray, rank: int, world: int) -> np.ndarray:
  """Clips of one rank's shard: every ``world``-th clip from ``rank``, so each shard
  mixes the datasets of a packed directory (stored one after another) alike."""
  return np.arange(rank, len(motion_ends), world)


def load_motion_shard(
  root: str, fk, loader_cls, rank: int, world: int, half_precision: bool, device: str
):
  """A ``MotionLoader`` over one rank's shard (``shard_clips``) of a packed motion
  directory: only the shard's frames are read (memory-mapped) and kept."""
  ends = np.load(os.path.join(root, "motion_ends.npy"))
  with open(os.path.join(root, "joint_names.json")) as fh:
    joints = json.load(fh)
  if joints != fk.joint_names:
    raise ValueError(f"motion joints {joints} are not the robot's {fk.joint_names}")
  names_path = os.path.join(root, "motion_names.json")
  names = None
  if os.path.exists(names_path):
    with open(names_path) as fh:
      names = json.load(fh)
  starts = np.concatenate([[0], ends[:-1]])
  clips = shard_clips(ends, rank, world)
  lengths = ends[clips] - starts[clips]
  motion = object.__new__(loader_cls)
  for name in MOTION_FIELDS:
    src = np.load(os.path.join(root, f"{name}.npy"), mmap_mode="r")
    out = np.empty((int(lengths.sum()), src.shape[1]), dtype=src.dtype)
    row = 0
    for c, n in zip(clips, lengths, strict=True):
      out[row : row + n] = src[starts[c] : starts[c] + n]
      row += n
    table = torch.from_numpy(out)
    if half_precision and name in HALF_FIELDS:
      setattr(motion, name, HalfTable(table, device))
    else:
      setattr(motion, name, table.to(device=device, dtype=torch.float32))
  motion.fk = fk
  motion.time_step_total = int(lengths.sum())
  motion.motion_ends = torch.as_tensor(
    np.cumsum(lengths), dtype=torch.long, device=device
  )
  all_names = names or [f"clip_{i}" for i in range(len(ends))]
  motion.motion_names = [all_names[c] for c in clips]
  return motion


def set_bin_count(cmd, bin_count: int) -> None:
  """Re-cut a ``MotionCommand``'s reset-sampling timeline into ``bin_count`` bins
  (its failure counts and external distribution restart uniform)."""
  cmd.bin_count = int(bin_count)
  dev = cmd._external_probs.device
  cmd.bin_failed_count = torch.zeros(cmd.bin_count, device=dev)
  cmd._current_bin_failed = torch.zeros(cmd.bin_count, device=dev)
  cmd._external_probs = torch.full((cmd.bin_count,), 1.0 / cmd.bin_count, device=dev)


@contextmanager
def _g1d_motion_loading(
  body_names: tuple[str, ...], half_precision: bool, shard: bool = False
):
  """Have ``MotionCommand.__init__`` build the G1-D kinematics (mjlab's needs a
  free-joint root) and, with ``half_precision``, a motion table that keeps
  ``HALF_FIELDS`` at half precision (loaded on the CPU first, so the float32
  copy never reaches the GPU). With ``shard`` and several ranks, each rank loads
  only its shard of a packed directory (``load_motion_shard``)."""
  original_fk = commands_module.ForwardKinematics
  original_loader = commands_module.MotionLoader

  def build_fk(mj_model, body_ids, joint_q_adr, body_rows, device="cpu", **_):
    del body_ids, joint_q_adr, body_rows
    return G1DForwardKinematics(mj_model, body_names, device=device)

  def build_loader(motion_file, fk, device="cpu"):
    world = distributed.world_size()
    if shard and world > 1:
      files = commands_module._resolve_motion_file(motion_file)
      if not (len(files) == 1 and os.path.isdir(files[0])):
        raise ValueError("shard_motions needs a packed motion directory")
      return load_motion_shard(
        files[0], fk, original_loader, distributed.rank(), world, half_precision, device
      )
    if not half_precision:
      return original_loader(motion_file, fk, device=device)
    motion = original_loader(motion_file, fk, device="cpu")
    motion.root_pos_w = motion.root_pos_w.to(device)
    for name in HALF_FIELDS:
      setattr(motion, name, HalfTable(getattr(motion, name), device))
    motion.motion_ends = motion.motion_ends.to(device)
    return motion

  commands_module.ForwardKinematics = build_fk
  commands_module.MotionLoader = build_loader
  try:
    yield
  finally:
    commands_module.ForwardKinematics = original_fk
    commands_module.MotionLoader = original_loader


def ghost_model(mj_model, rgba) -> object:
  """A copy of the scene showing only the robot, in ``rgba``: its visual geoms
  when it has them (``visual_mesh_dir``), else its colliders."""
  model = copy.deepcopy(mj_model)
  # Visual geoms are unnamed: find the robot's geoms by their bodies.
  robot = [
    g
    for g in range(model.ngeom)
    if model.body(model.geom_bodyid[g]).name.startswith("robot/")
  ]
  visual = [
    g for g in robot if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0
  ]
  shown = set(visual or robot)
  for g in range(model.ngeom):
    if g in shown:
      model.geom_rgba[g] = rgba
    else:
      model.geom_rgba[g, 3] = 0
  return model


class G1DMotionCommand(MotionCommand):
  """``MotionCommand`` on the G1-D: the reference joints are the 17 state joints
  and the root is ``AGV_link``, written to the planar and lift joints."""

  cfg: G1DMotionCommandCfg
  forced_frames: torch.Tensor | None = None
  """Per-env reset frames overriding the sampling mode (the benchmark plays each
  clip from its first frame)."""
  mode: torch.Tensor
  """Each env's mode, ``(num_envs, len(C.GOAL_PARTS))``: 1 for each part of the
  actor's goal it is given, 0 for each withheld (``set_goal_modes``)."""
  mode_index: torch.Tensor
  """Each env's mode as its position in ``set_goal_modes``'s dict, ``(num_envs,)``."""
  odometry_delay: torch.Tensor
  """Each env's odometry delay of the episode (control steps, ``(num_envs,)``), drawn
  by the ``odometry_delay`` event; the sim context hands it to the representation."""
  practice: FailureSampler | None = None
  """The runner's failure-driven resets, which then draw every start frame and end the
  practice episodes (``use_practice_end``)."""

  def __init__(self, cfg: G1DMotionCommandCfg, env: ManagerBasedRlEnv):
    with _g1d_motion_loading(
      tuple(cfg.body_names), cfg.half_precision_motions, cfg.shard_motions
    ):
      super().__init__(cfg, env)
    self.jm = G1DJointMap(self.robot.joint_names)
    self.state_limits = state_soft_limits(self.robot)
    world = distributed.world_size()
    if cfg.shard_motions and cfg.shard_fine_bins and world > 1:
      set_bin_count(self, self.bin_count * world)
    if float(env.scene.env_origins.abs().max()) != 0.0:
      raise ValueError("the G1-D runs with every env origin at 0 (env_spacing=0)")
    self.mode = torch.ones(self.num_envs, len(C.GOAL_PARTS), device=self.device)
    self.set_goal_modes(cfg.goal_modes)
    self.odometry_delay = torch.zeros(self.num_envs, device=self.device)

  def set_goal_modes(self, modes: dict[str, float]) -> None:
    """Draw each env's ``mode`` at its resets from ``modes``, a probability per
    ``C.GOAL_MODES`` name, as ScaleBFM draws from its ``mode_candidates``; empty:
    every part, always."""
    unknown = set(modes) - set(C.GOAL_MODES)
    if unknown:
      raise ValueError(f"goal modes are {sorted(C.GOAL_MODES)}, not {sorted(unknown)}")
    if modes and (min(modes.values()) <= 0 or abs(sum(modes.values()) - 1) > 1e-6):
      raise ValueError(
        f"goal mode probabilities must be positive and sum to 1: {modes}"
      )
    self.mode_table = torch.tensor(
      [[part in C.GOAL_MODES[name] for part in C.GOAL_PARTS] for name in modes],
      dtype=torch.float,
      device=self.device,
    )
    self._mode_probs = torch.tensor(list(modes.values()), device=self.device)
    self.mode_index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

  def _draw_modes(self, env_ids: torch.Tensor) -> None:
    """Each of ``env_ids`` draws the mode of the episode it starts."""
    if self._mode_probs.numel() and len(env_ids):
      drawn = torch.multinomial(self._mode_probs, len(env_ids), replacement=True)
      self.mode[env_ids] = self.mode_table[drawn]
      self.mode_index[env_ids] = drawn

  @property
  def robot_joint_pos(self) -> torch.Tensor:
    return self.jm.state_joints(self.robot.data.joint_pos)

  @property
  def robot_joint_vel(self) -> torch.Tensor:
    return self.jm.state_joints(self.robot.data.joint_vel)

  def _resample_command(self, env_ids: torch.Tensor):
    if self.forced_frames is not None:
      frames = self.forced_frames[env_ids]
    elif self.cfg.sampling_mode == "start":
      frames = torch.zeros_like(env_ids)
    elif self.cfg.sampling_mode == "uniform":
      frames = self._uniform_sampling(env_ids)
    elif self.cfg.sampling_mode == "external":
      frames = self._external_sampling(env_ids)
    else:
      assert self.cfg.sampling_mode == "adaptive"
      frames = self._adaptive_sampling(env_ids)

    on_last = torch.isin(frames, self.motion.motion_ends - 1)
    frames = torch.where(on_last, frames - 1, frames)
    self._draw_modes(env_ids)
    if self.practice is not None:
      fell = self._env.termination_manager.terminated[env_ids]
      self.practice.finish(env_ids, self.time_steps[env_ids], fell)
      frames, slots = self.practice.starts(env_ids, self.mode_index[env_ids])
    self.set_time_steps(env_ids, frames)

    n = len(env_ids)

    def u(ranges: dict[str, tuple[float, float]], key: str) -> torch.Tensor:
      lo, hi = ranges.get(key, (0.0, 0.0))
      return sample_uniform(lo, hi, (n,), device=self.device)

    root_pos = self.motion.root_pos_w[frames] + self._env.scene.env_origins[env_ids]
    root_pos[:, 0] += u(self.cfg.pose_range, "x")
    root_pos[:, 1] += u(self.cfg.pose_range, "y")
    root_ori = quat_mul(
      yaw_quat_from_angle(u(self.cfg.pose_range, "yaw")),
      self.motion.root_quat_w[frames],
    )
    # Differential drive: speed perturbed along the heading only, never sideways.
    yaw = heading_yaw(root_ori)
    dv = u(self.cfg.velocity_range, "x")
    root_lin_vel = self.motion.root_lin_vel_w[frames] + torch.stack(
      [dv * yaw.cos(), dv * yaw.sin(), torch.zeros_like(dv)], -1
    )
    root_ang_vel = self.motion.root_ang_vel_w[frames].clone()
    root_ang_vel[:, 2] += u(self.cfg.velocity_range, "yaw")
    joint_pos = self.joint_pos[env_ids] + sample_uniform(
      *self.cfg.joint_position_range, (n, C.NJ), device=self.device
    )
    self._write_reference_state_to_sim(
      env_ids,
      root_pos,
      root_ori,
      root_lin_vel,
      root_ang_vel,
      joint_pos,
      self.joint_vel[env_ids],
    )
    if self.practice is not None and self.practice.carried is not None:
      self.practice.carried.restore(env_ids, slots)
    self._pending_forward = True

  def _write_reference_state_to_sim(
    self,
    env_ids: torch.Tensor,
    root_pos: torch.Tensor,
    root_ori: torch.Tensor,
    root_lin_vel: torch.Tensor,
    root_ang_vel: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
  ) -> None:
    """Clip the state joints and write the AGV pose / twist to the planar joints,
    half the column to each lift slide."""
    joint_pos = torch.clip(joint_pos, self.state_limits[:, 0], self.state_limits[:, 1])
    jm = self.jm
    qpos = torch.zeros(len(env_ids), jm.num_joints, device=self.device)
    qvel = torch.zeros_like(qpos)
    root_pos = root_pos - self._env.scene.env_origins[env_ids]
    qpos[:, jm.base[0]], qpos[:, jm.base[1]] = root_pos[:, 0], root_pos[:, 1]
    qpos[:, jm.base[2]] = heading_yaw(root_ori)
    qvel[:, jm.base[0]], qvel[:, jm.base[1]] = root_lin_vel[:, 0], root_lin_vel[:, 1]
    qvel[:, jm.base[2]] = root_ang_vel[:, 2]
    for i in jm.lift:
      qpos[:, i] = 0.5 * joint_pos[:, 0]
      qvel[:, i] = 0.5 * joint_vel[:, 0]
    qpos[:, jm.upper] = joint_pos[:, 1:]
    qvel[:, jm.upper] = joint_vel[:, 1:]
    self.robot.write_joint_state_to_sim(qpos, qvel, env_ids=env_ids)
    self.robot.reset(env_ids=env_ids)

  def ghost_qpos(
    self, root_pos: torch.Tensor, root_quat: torch.Tensor, joint_pos: torch.Tensor
  ) -> np.ndarray:
    """Scene qpos posing the robot at a root (AGV) pose ``(3,)`` / ``(4,)`` with the
    17 state joints, the rest of the scene at zero: for ghost renderings."""
    jm = self.jm
    root_pos, root_quat, joint_pos = (
      t.detach().float().cpu().numpy() for t in (root_pos, root_quat, joint_pos)
    )
    w, x, y, z = root_quat
    joints = np.zeros(jm.num_joints)
    joints[jm.base[0]], joints[jm.base[1]] = root_pos[0], root_pos[1]
    joints[jm.base[2]] = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    joints[jm.lift] = 0.5 * joint_pos[0]
    joints[jm.upper] = joint_pos[1:]
    qpos = np.zeros(self._env.sim.mj_model.nq)
    qpos[self.robot.indexing.joint_q_adr.cpu().numpy()] = joints
    return qpos

  def _debug_vis_impl(self, visualizer) -> None:
    """The reference as a ghost robot (the free-joint ghost of ``MotionCommand``
    does not apply to the planar root)."""
    if self.cfg.viz.mode != "ghost":
      return
    if self._ghost_model is None:
      self._ghost_model = ghost_model(self._env.sim.mj_model, self._ghost_color)
    origins = self._env.scene.env_origins
    for batch in visualizer.get_env_indices(self.num_envs):
      frame = self.time_steps[batch]
      qpos = self.ghost_qpos(
        self.motion.root_pos_w[frame] + origins[batch],
        self.motion.root_quat_w[frame],
        self.motion.joint_pos[frame],
      )
      visualizer.add_ghost_entity(
        qpos,
        model=self._ghost_model,
        alpha=float(self._ghost_color[3]),
        label=f"ghost_{batch}",
      )


@dataclass(kw_only=True)
class G1DMotionCommandCfg(MotionCommandCfg):
  half_precision_motions: bool = False
  """Keep the motion table at half precision (``HALF_FIELDS``) to fit a large
  library next to training; float32 otherwise."""
  shard_motions: bool = False
  """With several ranks, each loads only its shard of the packed motion directory
  (every world-size-th clip), so a card holds 1 / world of the library instead of
  all of it. Evaluation (one rank) always loads the whole directory."""
  shard_fine_bins: bool = False
  """With ``shard_motions``, cut each shard into world-size times as many
  reset-sampling bins, about as many as the whole library has: every rank's reset
  sampler then gets the samples per bin of an unsharded run instead of
  world-size times more."""
  world_reward: bool = False
  """Score every tracked body against its reference in the world frame, as ScaleBFM
  does, instead of re-anchoring the bodies at the robot's chassis; the two chassis
  terms go (``apply_reward_rule``). The world model's reward follows. Training the
  G1-D turns it on unless the command line sets it (``apply_g1d_env_defaults``)."""
  failure_rule: Literal["soft", "strict"] = "soft"
  """The failure rules (``FAILURE_RULE_PRESETS``), set on the terminations by
  ``apply_failure_rule``; the world model's imagined termination follows."""
  world_failure: bool = True
  """Set with the failure rules (``set_failure_rule``): the upper-body rule
  measures each body against its reference in the world frame instead of
  re-anchored at the robot's chassis."""
  goal_modes: dict[str, float] = field(default_factory=dict)
  """ScaleBFM's modes: at every reset each env draws one of these
  (``C.GOAL_MODES``) with its probability and keeps it for the episode, the parts
  of the actor's goal it is given (``G1DMotionCommand.mode``). Empty: every part,
  always. Set from the runner's ``g1d_goal_modes``."""

  def build(self, env: ManagerBasedRlEnv) -> G1DMotionCommand:
    return G1DMotionCommand(self, env)


def _cmd(env: ManagerBasedRlEnv) -> G1DMotionCommand:
  return cast(G1DMotionCommand, env.command_manager.get_term("motion"))


# ---------------------------------------------------------------------------
# State and proprio
# ---------------------------------------------------------------------------


def g1d_full_state(env: ManagerBasedRlEnv) -> torch.Tensor:
  """GenCoord full state ``[root_pos, root_quat, qj, root_lin_vel_w, root_ang_vel_w,
  vj]`` with the AGV as root, read from the joints (fresh after a physics step)."""
  cmd = _cmd(env)
  jm = cmd.jm
  q, qd = cmd.robot.data.joint_pos, cmd.robot.data.joint_vel
  x, y, yaw = q[:, jm.base[0]], q[:, jm.base[1]], q[:, jm.base[2]]
  zero = torch.zeros_like(x)
  root_pos = torch.stack([x, y, torch.full_like(x, C.AGV_HEIGHT)], -1)
  lin = torch.stack([qd[:, jm.base[0]], qd[:, jm.base[1]], zero], -1)
  ang = torch.stack([zero, zero, qd[:, jm.base[2]]], -1)
  return torch.cat(
    [
      root_pos,
      yaw_quat_from_angle(yaw),
      jm.state_joints(q),
      lin,
      ang,
      jm.state_joints(qd),
    ],
    -1,
  )


def _split_state(state: torch.Tensor):
  nj = C.NJ
  return (
    state[:, 0:3],
    state[:, 3:7],
    state[:, 7 : 7 + nj],
    state[:, 7 + nj : 10 + nj],
    state[:, 10 + nj : 13 + nj],
    state[:, 13 + nj :],
  )


def g1d_projected_gravity(env: ManagerBasedRlEnv) -> torch.Tensor:
  quat = _split_state(g1d_full_state(env))[1]
  down = torch.zeros(env.num_envs, 3, device=env.device)
  down[:, 2] = -1.0
  return quat_apply_inverse(quat, down)


def g1d_base_ang_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The AGV's angular velocity in its frame (an ideal IMU on the chassis)."""
  _, quat, _, _, ang, _ = _split_state(g1d_full_state(env))
  return quat_apply_inverse(quat, ang)


def g1d_joint_pos_rel(env: ManagerBasedRlEnv) -> torch.Tensor:
  """State joints with the encoder bias, minus the defaults (``joint_pos_rel``,
  ``biased=True``); the column's bias is the sum of its slides'."""
  cmd = _cmd(env)
  biased = cmd.jm.state_joints(cmd.robot.data.joint_pos + cmd.robot.data.encoder_bias)
  return biased - biased.new_tensor(default_state_q())


def g1d_joint_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
  cmd = _cmd(env)
  return cmd.jm.state_joints(cmd.robot.data.joint_vel)


def g1d_last_action(env: ManagerBasedRlEnv) -> torch.Tensor:
  return effective_action(env.action_manager.action)


# The goal terms of ``supermimic.tasks.env_cfgs`` on the G1-D state (importing
# them from there would import the task registry, which imports this module).


def g1d_goal_window(env: ManagerBasedRlEnv) -> torch.Tensor:
  cmd = _cmd(env)
  return motion_goal_window(cmd.motion, cmd.time_steps)


def _anchor_window(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  cmd = _cmd(env)
  target_pos, target_quat = motion_anchor_window(cmd.motion, cmd.time_steps)
  root = g1d_full_state(env)
  return assemble_anchor_window(root[:, :3], root[:, 3:7], target_pos, target_quat)


def g1d_anchor_window_pos(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _anchor_window(env)[0]


def g1d_anchor_window_ori(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _anchor_window(env)[1]


def g1d_anchor_pos_b(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The current reference chassis position in the robot root frame."""
  return _anchor_window(env)[0][:, :3]


def _goal_group() -> ObservationGroupCfg:
  """GenCoord's goal group with the current reference chassis position after the
  command, the layout of ``G1DRepresentation.compute_wm_goal``; the actor goal
  drops only ``motion_anchor_pos_b``, so it keeps ``anchor_pos``."""
  return ObservationGroupCfg(
    terms={
      "command": ObservationTermCfg(func=g1d_goal_window),
      "anchor_pos": ObservationTermCfg(func=g1d_anchor_pos_b),
      "motion_anchor_pos_b": ObservationTermCfg(func=g1d_anchor_window_pos),
      "motion_anchor_ori_b": ObservationTermCfg(func=g1d_anchor_window_ori),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )


def _actor_group() -> ObservationGroupCfg:
  """Sensor proprio ``[projected_gravity, base_ang_vel, joint_pos, joint_vel,
  actions]``, the G1's order; noise is owned by the representation."""
  return ObservationGroupCfg(
    terms={
      "projected_gravity": ObservationTermCfg(func=g1d_projected_gravity),
      "base_ang_vel": ObservationTermCfg(func=g1d_base_ang_vel),
      "joint_pos": ObservationTermCfg(func=g1d_joint_pos_rel),
      "joint_vel": ObservationTermCfg(func=g1d_joint_vel),
      "actions": ObservationTermCfg(func=g1d_last_action),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )


# ---------------------------------------------------------------------------
# Reward and failure rules
# ---------------------------------------------------------------------------

# (term, weight, std) of the G1's tracking reward (mjlab's tracking cfg).
TRACKING_TERMS = (
  ("motion_global_root_pos", 0.5, 0.3),
  ("motion_global_root_ori", 0.5, 0.4),
  ("motion_body_pos", 1.0, 0.3),
  ("motion_body_ori", 1.0, 0.4),
  ("motion_body_lin_vel", 1.0, 1.0),
  ("motion_body_ang_vel", 1.0, 3.14),
)
ACTION_RATE_WEIGHT = -0.1
JOINT_LIMIT_WEIGHT = -2.0
# ``world_reward``: the body terms alone, each body against its reference in the
# world frame (ScaleBFM's rule); the chassis is a tracked body.
WORLD_TRACKING_TERMS = TRACKING_TERMS[2:]
# The wrist links, whose world-frame error the benchmark reports, and the palm
# keypoints on them (``C.URR_OFFSETS``), whose world-frame error it reports too.
WRIST_ROWS = [
  C.TRACKED_BODIES.index(n) for n in ("left_wrist_yaw_link", "right_wrist_yaw_link")
]
PALM_OFFSETS = C.URR_OFFSETS[1:3]
# PartyMimic's end-effector kernel is half the body position kernel wide.
PALM_KERNEL_STD_MULT = 0.5


def palm_world_sq_err(
  body_pos: torch.Tensor,
  body_rot: torch.Tensor,
  ref_pos: torch.Tensor,
  ref_quat: torch.Tensor,
) -> torch.Tensor:
  """``(...)`` mean squared world distance of the two palm points to their
  references (``body_rot`` rotation matrices of the tracked bodies)."""
  palm = body_pos.new_tensor(PALM_OFFSETS)
  pos = body_pos[..., WRIST_ROWS, :] + (
    body_rot[..., WRIST_ROWS, :, :] @ palm.unsqueeze(-1)
  ).squeeze(-1)
  ref = ref_pos[..., WRIST_ROWS, :] + quat_apply(
    ref_quat[..., WRIST_ROWS, :], palm.expand(*ref_pos.shape[:-2], -1, -1)
  )
  return ((pos - ref) ** 2).sum(-1).mean(-1)


def tracking_errors(
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
  body_pos: torch.Tensor,
  body_rot: torch.Tensor,
  body_lin_vel: torch.Tensor,
  body_ang_vel: torch.Tensor,
  ref_pos: torch.Tensor,
  ref_quat: torch.Tensor,
  ref_lin_vel: torch.Tensor,
  ref_ang_vel: torch.Tensor,
) -> torch.Tensor:
  """``(..., 6)`` squared errors of ``TRACKING_TERMS``, as
  :func:`supermimic.utils.tracking_reward.tracking_reward` scores them."""
  tgt_pos, tgt_mat, tgt_lin_vel, tgt_ang_vel = _reanchor_targets(
    ref_pos, ref_quat, ref_lin_vel, ref_ang_vel, torch.cat([root_pos, root_quat], -1)
  )
  return torch.stack(
    [
      ((body_pos[..., 0, :] - ref_pos[..., 0, :]) ** 2).sum(-1),
      rotation_error_magnitude(
        body_rot[..., 0, :, :], matrix_from_quat(ref_quat[..., 0, :])
      )
      ** 2,
      ((body_pos - tgt_pos) ** 2).sum(-1).mean(-1),
      (rotation_error_magnitude(body_rot, tgt_mat) ** 2).mean(-1),
      ((body_lin_vel - tgt_lin_vel) ** 2).sum(-1).mean(-1),
      ((body_ang_vel - tgt_ang_vel) ** 2).sum(-1).mean(-1),
    ],
    dim=-1,
  )


def world_tracking_errors(
  body_pos: torch.Tensor,
  body_rot: torch.Tensor,
  body_lin_vel: torch.Tensor,
  body_ang_vel: torch.Tensor,
  ref_pos: torch.Tensor,
  ref_quat: torch.Tensor,
  ref_lin_vel: torch.Tensor,
  ref_ang_vel: torch.Tensor,
) -> torch.Tensor:
  """``(..., 4)`` squared errors of ``WORLD_TRACKING_TERMS``: every tracked body
  against its reference in the world frame, nothing re-anchored."""
  return torch.stack(
    [
      ((body_pos - ref_pos) ** 2).sum(-1).mean(-1),
      (rotation_error_magnitude(body_rot, matrix_from_quat(ref_quat)) ** 2).mean(-1),
      ((body_lin_vel - ref_lin_vel) ** 2).sum(-1).mean(-1),
      ((body_ang_vel - ref_ang_vel) ** 2).sum(-1).mean(-1),
    ],
    dim=-1,
  )


def world_tracking_reward(
  body_pos: torch.Tensor,
  body_rot: torch.Tensor,
  body_lin_vel: torch.Tensor,
  body_ang_vel: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  ref_pos: torch.Tensor,
  ref_quat: torch.Tensor,
  ref_lin_vel: torch.Tensor,
  ref_ang_vel: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  dt: float,
  pos_ori_std_scale: float = 1.0,
  palm_kernel: float = 0.0,
) -> torch.Tensor:
  """The ``world_reward`` env's step reward, as its reward manager sums
  ``_terms_from``: ``action`` and ``last_action`` are the effective ones and
  ``joint_state`` is ``[qj, vj]``. ``pos_ori_std_scale`` scales the position and
  orientation kernel widths (the world model's training reward only).
  ``palm_kernel`` > 0 adds PartyMimic's end-effector kernel (``--wrist_kernel``)
  on the palm points, this weight times exp(-e / std^2): e the palms' mean squared
  world distance, std half the (scaled) body position width."""
  err = world_tracking_errors(
    body_pos,
    body_rot,
    body_lin_vel,
    body_ang_vel,
    ref_pos,
    ref_quat,
    ref_lin_vel,
    ref_ang_vel,
  )
  scales = (pos_ori_std_scale, pos_ori_std_scale, 1.0, 1.0)
  reward = sum(
    weight * torch.exp(-err[..., i] / (std * scales[i]) ** 2)
    for i, (_, weight, std) in enumerate(WORLD_TRACKING_TERMS)
  )
  if palm_kernel > 0:
    e = palm_world_sq_err(body_pos, body_rot, ref_pos, ref_quat)
    std = PALM_KERNEL_STD_MULT * WORLD_TRACKING_TERMS[0][2] * pos_ori_std_scale
    reward = reward + palm_kernel * torch.exp(-e / std**2)
  action_rate = ((action - last_action) ** 2).sum(-1)
  joint_pos, _ = joint_state.chunk(2, dim=-1)
  lo, hi = soft_joint_pos_limits.unbind(-1)
  joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)
  return dt * (
    reward + ACTION_RATE_WEIGHT * action_rate + JOINT_LIMIT_WEIGHT * joint_limit
  )


def _step_terms(env: ManagerBasedRlEnv) -> dict[str, torch.Tensor]:
  """Reward kernels, penalties and failure errors on the post-step state, once per
  env step (the termination and reward managers both read them)."""
  key = int(env.common_step_counter)
  cache = env.__dict__.get("_g1d_step_terms")
  if cache is not None and cache[0] == key:
    return cache[1]
  cmd = _cmd(env)
  state = g1d_full_state(env)
  offset = env.__dict__.setdefault(
    "_g1d_torso_offset", torso_offset_xz(env.sim.mj_model)
  )
  terms = (_compiled_terms_from if state.is_cuda else _terms_from)(
    cmd.motion.fk,
    state,
    cmd._body_pos_w,
    cmd._body_quat_w,
    cmd._body_lin_vel_w,
    cmd._body_ang_vel_w,
    env.action_manager.action,
    env.action_manager.prev_action,
    cmd.state_limits,
    cmd.joint_pos,
    offset,
    cmd.cfg.world_reward,
    cmd.cfg.world_failure,
  )
  env.__dict__["_g1d_step_terms"] = (key, terms)
  return terms


def _terms_from(
  fk: G1DForwardKinematics,
  state: torch.Tensor,
  ref_pos: torch.Tensor,
  ref_quat: torch.Tensor,
  ref_lin_vel: torch.Tensor,
  ref_ang_vel: torch.Tensor,
  action: torch.Tensor,
  prev_action: torch.Tensor,
  state_limits: torch.Tensor,
  ref_joint_pos: torch.Tensor,
  offset: tuple[float, float],
  world_reward: bool = False,
  world_failure: bool = False,
) -> dict[str, torch.Tensor]:
  """``_step_terms`` from the post-step state and the reference."""
  root_pos, root_quat, qj, lin, ang, vj = _split_state(state)
  pos, quat, lin_b, ang_b = fk(root_pos, root_quat, qj, lin, ang, vj)
  rot = matrix_from_quat(quat)
  refs = (ref_pos, ref_quat, ref_lin_vel, ref_ang_vel)
  if world_reward:
    err = world_tracking_errors(pos, rot, lin_b, ang_b, *refs)
    rule = WORLD_TRACKING_TERMS
  else:
    err = tracking_errors(root_pos, root_quat, pos, rot, lin_b, ang_b, *refs)
    rule = TRACKING_TERMS
  terms = {
    name: torch.exp(-err[:, i] / std**2) for i, (name, _, std) in enumerate(rule)
  }
  action, prev = effective_action(action), effective_action(prev_action)
  terms["action_rate_l2"] = ((action - prev) ** 2).sum(-1)
  lo, hi = state_limits.unbind(-1)
  terms["joint_limit"] = ((lo - qj).clamp(min=0) + (qj - hi).clamp(min=0)).sum(-1)
  terms["failure"] = failure_errors(
    root_pos, pos, quat, root_quat, ref_pos, ref_quat, offset, world_failure
  )
  tgt_pos = _reanchored_pos(ref_pos, ref_quat, root_pos, root_quat)
  terms["upper_err"] = (tgt_pos[:, 1:] - pos[:, 1:]).norm(dim=-1).mean(-1)
  world = (ref_pos - pos).norm(dim=-1)
  terms["upper_world_err"] = world[:, 1:].mean(-1)
  terms["wrist_world_err"] = world[:, WRIST_ROWS].mean(-1)
  palm = pos.new_tensor(PALM_OFFSETS).expand(pos.shape[0], -1, -1)
  palm_err = ref_pos[:, WRIST_ROWS] + quat_apply(ref_quat[:, WRIST_ROWS], palm)
  palm_err = palm_err - pos[:, WRIST_ROWS] - quat_apply(quat[:, WRIST_ROWS], palm)
  terms["palm_world_err"] = palm_err.norm(dim=-1).mean(-1)
  terms["joint_err"] = (qj[:, 1:] - ref_joint_pos[:, 1:]).abs().mean(-1)
  terms["column_err"] = (qj[:, 0] - ref_joint_pos[:, 0]).abs()
  return terms


# The env step is launch-bound: eagerly these terms are some 900 small kernels.
_compiled_terms_from = torch.compile(_terms_from, dynamic=False)


def g1d_reward_term(env: ManagerBasedRlEnv, name: str) -> torch.Tensor:
  return _step_terms(env)[name]


def g1d_failure(env: ManagerBasedRlEnv, rule: str, threshold: float) -> torch.Tensor:
  return _step_terms(env)["failure"][:, FAILURE_RULES.index(rule)] > threshold


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


WRIST_BODIES = ("left_wrist_yaw_link", "right_wrist_yaw_link")


@requires_model_fields("body_mass", recompute=RecomputeLevel.set_const)
def wrist_payload(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  kg_range: tuple[float, float],
  p_none: float,
  asset_cfg: SceneEntityCfg,
) -> None:
  """PartyMimic's hidden wrist payload: a point mass at each wrist link's center of
  mass (no inertia), drawn per env: none with probability ``p_none``, else uniform
  in ``kg_range`` at each wrist independently."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  ids = env.scene[asset_cfg.name].indexing.body_ids[asset_cfg.body_ids]
  lo, hi = kg_range
  kg = lo + (hi - lo) * torch.rand(len(env_ids), len(ids), device=env.device)
  kg = kg * (torch.rand(len(env_ids), 1, device=env.device) >= p_none)
  default = env.sim.get_default_field("body_mass")[ids]
  env.sim.model.body_mass[env_ids[:, None], ids] = default + kg


def add_wrist_payload(
  cfg: ManagerBasedRlEnvCfg, kg_range: tuple[float, float], p_none: float = 0.25
) -> None:
  """Add ``wrist_payload`` once per env (startup; PartyMimic leaves a quarter of the
  envs unloaded) and let the column carry it as
  the real lead-screw column does (``lift_carries_its_load``, after it). The sim
  context gives the world model and the critic each wrist's load; the actor does
  not see it."""
  cfg.events["wrist_payload"] = EventTermCfg(
    mode="startup",
    func=wrist_payload,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", body_names=WRIST_BODIES, preserve_order=True
      ),
      "kg_range": kg_range,
      "p_none": p_none,
    },
  )
  cfg.events["lift_load"] = EventTermCfg(mode="startup", func=lift_carries_its_load)


def chassis_response(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  jitter: int,
  limit_scale: tuple[float, float],
) -> None:
  """Reset event: draw each env's body-sysid chassis response for the episode
  (``G1DAction.randomize_response``)."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env.action_manager.get_term("joint_pos").randomize_response(
    env_ids, jitter, limit_scale
  )


def use_body_sysid(cfg: ManagerBasedRlEnvCfg, randomize: bool = False) -> None:
  """Train or evaluate on the real robot's body sysid: the action term's chassis
  response and column height command (``G1DActionCfg.body_sysid``, on the stiff
  chassis drives) and the robot's waist and column drives (``_actuators``).
  ``randomize`` draws each episode's chassis response (``chassis_response``); the
  sim context gives it to the world model and the critic."""
  cfg.actions["joint_pos"].stiff_chassis = True
  cfg.actions["joint_pos"].body_sysid = True
  robot = cfg.scene.entities["robot"]
  robot.articulation.actuators = get_g1d_robot_cfg(
    body_sysid=True
  ).articulation.actuators
  cfg.events.pop("chassis_response", None)
  if randomize:
    cfg.events["chassis_response"] = EventTermCfg(
      mode="reset",
      func=chassis_response,
      params={"jitter": C.SYSID_DELAY_JITTER, "limit_scale": C.SYSID_LIMIT_SCALE},
    )


def use_self_collision(cfg: ManagerBasedRlEnvCfg) -> None:
  """Let the robot's collision geoms touch each other (``SELF_COLLISION``), as
  SuperMimic's G1 and ScaleBFM's do and the platform's robot does by default;
  ``SELF_COLLISION_EXCLUDES`` stay apart."""
  cfg.scene.entities["robot"].collisions = (SELF_COLLISION,)


def odometry_delay(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, steps: tuple[int, int]
) -> None:
  """Reset event: draw each env's odometry delay for the episode, a whole number of
  control steps in ``steps`` (both ends included)."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  lo, hi = steps
  drawn = torch.randint(lo, hi + 1, (len(env_ids),), device=env.device)
  _cmd(env).odometry_delay[env_ids] = drawn.float()


def use_odometry_delay(cfg: ManagerBasedRlEnvCfg, steps: tuple[int, int]) -> None:
  """Build the actor's goal from the robot's pose ``steps`` control steps ago, drawn
  per episode (``odometry_delay``; the real robot's odometry reports its pose about
  0.105 s late). The sim context gives each episode's delay to the representation
  (``G1DRepresentation.odometry_delay``), the world model and the critic."""
  cfg.events["odometry_delay"] = EventTermCfg(
    mode="reset", func=odometry_delay, params={"steps": tuple(steps)}
  )


def apply_plant(
  cfg: ManagerBasedRlEnvCfg, plant: dict, sim_context: bool = False
) -> None:
  """Put ``cfg`` on the plant a checkpoint trained on (its ``run.json`` "plant"). A
  randomized chassis response keeps its event at the nominal response when
  ``sim_context`` (the world model reads its columns), and so does the odometry
  delay, at the middle of its range; the benchmark gives the actor that delay
  itself (``G1DRepresentation.odometry_delay``)."""
  act = cfg.actions["joint_pos"]
  act.stiff_chassis = plant.get("chassis") in ("stiff", "sysid")
  act.waist_vel_limit = float(plant.get("waist_vel_limit", 0.0))
  if plant.get("self_collision"):
    use_self_collision(cfg)
  if sim_context and "odometry_delay" in plant:
    middle = round(sum(plant["odometry_delay"]) / 2)
    use_odometry_delay(cfg, (middle, middle))
  if plant.get("chassis") != "sysid":
    return
  random = sim_context and plant.get("chassis_response") == "random"
  use_body_sysid(cfg, randomize=random)
  act.chassis_exact_lag = plant.get("chassis_lag") == "exact"
  if random:
    cfg.events["chassis_response"].params.update(jitter=0, limit_scale=(1.0, 1.0))


def use_hands(
  cfg: ManagerBasedRlEnvCfg, hands: str, visual_mesh_dir: str | None = None
) -> None:
  """Put ``hands`` on the robot (``load_spec``, with ``visual_mesh_dir``'s visual
  geoms if given). Other than the Dex3 ones the column holds them, as the real lead
  screw does (``lift_carries_its_load``, moved after every other event so it reads
  the final masses)."""
  if hands == "dex3":
    return
  spec_fn = get_g1d_robot_cfg(visual_mesh_dir, hands).spec_fn
  cfg.scene.entities["robot"].spec_fn = spec_fn
  cfg.events.pop("lift_load", None)
  cfg.events["lift_load"] = EventTermCfg(mode="startup", func=lift_carries_its_load)


def g1d_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """G1-D tracking with GenCoord's observation groups (``actor``, ``full_state``,
  ``goal``) and the three DR events the sim context reads."""
  commands = {
    "motion": G1DMotionCommandCfg(
      entity_name="robot",
      resampling_time_range=(1.0e9, 1.0e9),
      debug_vis=False,
      motion_file="",
      anchor_body_name=C.ROOT_BODY,
      body_names=C.TRACKED_BODIES,
      pose_range={"x": (-0.05, 0.05), "y": (-0.05, 0.05), "yaw": (-0.2, 0.2)},
      velocity_range={"x": (-0.5, 0.5), "yaw": (-0.78, 0.78)},
      joint_position_range=(-0.1, 0.1),
    )
  }
  observations = {
    "actor": _actor_group(),
    "full_state": ObservationGroupCfg(
      terms={"state": ObservationTermCfg(func=g1d_full_state)},
      concatenate_terms=True,
      enable_corruption=False,
    ),
    "goal": _goal_group(),
  }
  # Event names are the ones SimContext reads.
  events = {
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=COLLISION_GEOMS),
        "operation": "abs",
        "ranges": (0.3, 1.2),
        "shared_random": True,
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
        "operation": "add",
        "ranges": {0: (-0.025, 0.025), 1: (-0.05, 0.05), 2: (-0.05, 0.05)},
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=(C.LIFT_JOINTS[0], *C.UPPER_JOINTS)
        ),
        "bias_range": (-0.01, 0.01),
      },
    ),
  }
  rewards = {
    name: RewardTermCfg(func=g1d_reward_term, weight=weight, params={"name": name})
    for name, weight, _ in TRACKING_TERMS
  }
  rewards["action_rate_l2"] = RewardTermCfg(
    func=g1d_reward_term, weight=ACTION_RATE_WEIGHT, params={"name": "action_rate_l2"}
  )
  rewards["joint_limit"] = RewardTermCfg(
    func=g1d_reward_term, weight=JOINT_LIMIT_WEIGHT, params={"name": "joint_limit"}
  )
  terminations = {
    "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
    "motion_end": TerminationTermCfg(
      func=track_mdp.motion_end, time_out=True, params={"command_name": "motion"}
    ),
  }

  cfg = ManagerBasedRlEnvCfg(
    # Every env origin at 0: the base is fixed to the world through the planar
    # joints and every env is its own MuJoCo Warp world, so nothing overlaps.
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=1,
      env_spacing=0.0,
      entities={"robot": get_g1d_robot_cfg()},
    ),
    observations=observations,
    actions={"joint_pos": G1DActionCfg(entity_name="robot")},
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="torso_link",
      distance=2.8,
      fovy=55.0,
      elevation=-5.0,
      azimuth=120.0,
    ),
    sim=SimulationCfg(
      nconmax=35,
      njmax=250,
      mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20),
    ),
    decimation=4,
    episode_length_s=10.0,
  )
  if play:
    cfg.episode_length_s = int(1e9)
    motion = cfg.commands["motion"]
    assert isinstance(motion, G1DMotionCommandCfg)
    motion.pose_range = {}
    motion.velocity_range = {}
    motion.joint_position_range = (0.0, 0.0)
    motion.sampling_mode = "start"
  apply_failure_rule(cfg)
  return cfg


def practice_end(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Time out the practice episodes that are past the segment they practise."""
  cmd = _cmd(env)
  if cmd.practice is None:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  return cmd.practice.due(cmd.time_steps)


def use_practice_end(cfg: ManagerBasedRlEnvCfg) -> None:
  """Let ``G1DMotionCommand.practice`` end its episodes (``FailureSampler.due``)."""
  cfg.terminations["practice_end"] = TerminationTermCfg(
    func=practice_end, time_out=True
  )


def set_failure_rule(cfg: ManagerBasedRlEnvCfg, rule: FailureRule) -> None:
  """Make ``rule`` the env's failure terminations, one per rule of ``FAILURE_RULES``
  with a threshold, and set the motion command's ``world_failure`` with it."""
  motion = cfg.commands["motion"]
  assert isinstance(motion, G1DMotionCommandCfg)
  motion.world_failure = rule.world_upper
  for name, threshold in zip(FAILURE_RULES, rule.thresholds(), strict=True):
    cfg.terminations.pop(name, None)
    if threshold > 0:
      cfg.terminations[name] = TerminationTermCfg(
        func=g1d_failure, params={"rule": name, "threshold": threshold}
      )


def apply_failure_rule(cfg: ManagerBasedRlEnvCfg) -> None:
  """Set the env's failure rules to the motion command's ``failure_rule``. Call
  once the command cfg is final, before the env is built."""
  motion = cfg.commands["motion"]
  assert isinstance(motion, G1DMotionCommandCfg)
  set_failure_rule(cfg, FAILURE_RULE_PRESETS[motion.failure_rule])


def apply_reward_rule(cfg: ManagerBasedRlEnvCfg) -> None:
  """Drop the two chassis terms under ``world_reward``: the chassis is a tracked
  body, so the world-frame body terms already score where it is. Call once the
  command cfg is final, before the env is built."""
  motion = cfg.commands["motion"]
  assert isinstance(motion, G1DMotionCommandCfg)
  if motion.world_reward:
    for name, _, _ in TRACKING_TERMS[:2]:
      cfg.rewards.pop(name, None)
