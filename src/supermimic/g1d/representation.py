"""GenCoord representation of the G1-D.

The full state is GenCoord's with ``AGV_link`` as the root and the 17 state joints
``[column, 16 upper]``, so the dynamics, integration and reward are GenCoord's.
The G1-D adds:

* the tanh-saturated chassis / column action wherever an action is scored or
  observed (the plant acts on it; ``Dynamics.proc`` applies it with ``tanh_mask``);
* the column's encoder bias and its own proprio noise (metres, m/s);
* its own world-model loss channels for the column (metres): at the joint nominal
  (0.1 rad) a 0.42 m stroke would barely count;
* the failure rules as the imagined termination (``normalized_failure_error``);
* the column height error as a critic-only input (``critic_extra``);
* the actor's goal carries the reference chassis position in the robot frame
  (``anchor_pos`` of the goal group), noised in training like odometry; or, with
  ``chassis_window``, every window frame's reference chassis position and heading
  in the robot frame, the odometry noise on the robot's own pose;
* optionally the URR keypoints (``urr.py``) in place of the reference joints in
  the actor's goal (``actor_goal="urr"``), and the window's and the robot's own
  keypoints as critic inputs (``critic_urr``);
* optionally ScaleBFM's modes (``goal_modes``): the robot-frame goal's parts
  (``actor_goal_parts``), of which each episode's mode gives the actor some.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_inv,
  quat_mul,
  subtract_frame_transforms,
)

from supermimic.g1d import constants as C
from supermimic.g1d.env_cfg import (
  FAILURE_RULES,
  G1DJointMap,
  effective_action,
  failure_errors,
  state_soft_limits,
  torso_offset_xz,
  world_tracking_reward,
  yaw_quat_from_angle,
)
from supermimic.g1d.robot import default_state_q
from supermimic.g1d.urr import (
  motion_urr_rows,
  motion_urr_table,
  urr_body_frames,
  urr_features,
  urr_offsets,
)
from supermimic.representations import (
  GOAL_REL_ORI_DIM,
  GOAL_REL_POS_DIM,
  NUM_GOAL_FRAMES,
  GenCoordRepresentation,
  StateRepresentation,
  _compiled_assemble_goal,
  assemble_anchor_window,
  goal_window_indices,
  motion_anchor_window,
  motion_goal_window,
)
from supermimic.utils.gencoord_helpers import decompose_rep_state
from supermimic.utils.helpers import quat_to_rot6d
from supermimic.utils.tracking_reward import tracking_reward

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.tracking.mdp.commands import MotionLoader

  from supermimic.sim_context import SimContext


ACTOR_GOALS = ("joints", "urr", "urr_robot", "urr_robot_rel")
ROBOT_FRAME_GOALS = ("urr_robot", "urr_robot_rel")
"""Actor goals of ScaleBFM's form, every part in the robot's own chassis frame."""
ROBOT_FRAME_PARTS = len(C.GOAL_PARTS)  # the chassis, then the URR keypoints
ROBOT_FRAME_DIM = {"urr_robot": 3 + 6, "urr_robot_rel": 2 * (3 + 6)}
"""Per part and window frame: ``[pos, rot6d]``, with ``"urr_robot_rel"`` then
``[pos, pos_rel, rot6d, rot_rel6d]``."""


class G1DRepresentation(GenCoordRepresentation):
  LOSS_WEIGHT_CONFIG = {
    **StateRepresentation.LOSS_WEIGHT_CONFIG,
    "joint_pos": "nominal_error_joint_pos",
    "joint_vel": "nominal_error_joint_vel",
    "column_pos": "nominal_error_column_pos",
    "column_vel": "nominal_error_column_vel",
  }

  critic_extra_dim = 1  # the column error; more with critic_urr (per instance)
  actor_goal_noise: bool = True
  """Noise the actor's reference chassis position (training); off to evaluate."""

  def __init__(
    self,
    device: torch.device | str,
    actor_goal: str = "joints",
    critic_urr: bool = False,
    chassis_window: bool = False,
    urr_table: bool = True,
    planar_chassis: bool = False,
    urr_body_point: str = "waist",
    goal_modes: bool = False,
    diff_drive: bool = False,
    odometry_delay: tuple[int, int] | None = None,
    goal_noise: float = 0.0,
    odometry_noise: bool = True,
  ):
    """``actor_goal``: per window frame the reference joints and their velocities
    (``"joints"``), the reference URR keypoint pose in that frame's reference
    chassis frame (``"urr"``), or ScaleBFM's per-body targets in the robot's own
    chassis frame (``"urr_robot"``: each part's position and orientation;
    ``"urr_robot_rel"``: also its offset and turn from the robot's own part; see
    ``_robot_frame_goal``), which need ``chassis_window`` for their odometry
    noise. ``critic_urr`` also gives the critic the window's
    keypoint poses and twists and the robot's own. ``chassis_window`` gives the
    actor every window frame's reference chassis position (not only the current
    one's) with its heading. ``urr_table``: tabulate the motion's keypoints once;
    without it they are computed from the reference on each use (no table, the
    same values). ``planar_chassis``: the world model moves the chassis only in
    the plane, as the plant does (``apply_prediction``). ``urr_body_point``: the
    body keypoint at the ``waist`` or at the ``chest`` (``URR_BODY_OFFSETS``), for
    the actor's goal and the critic's keypoints alike. ``goal_modes``: the actor
    trains on ScaleBFM's modes, so its robot-frame goal comes in parts
    (``actor_goal_parts``) that each episode's mode gives or withholds.
    ``diff_drive`` (with ``planar_chassis``): the imagined chassis also never moves
    sideways in its own frame, as the plant's differential drive
    (``apply_prediction``). ``odometry_delay`` (with ``chassis_window``): the actor's
    goal comes from the robot's pose that many control steps ago, each episode's
    count from the sim context (``use_odometry_delay``), the range's middle without
    one (``_odometry_pose``). ``goal_noise`` (robot-frame goals): while
    ``actor_goal_noise``, uniform noise of this half-width on every entry of the
    actor's goal, as ScaleBFM's actor reads its targets; the world model and the
    critic read the clean ``wm_goal``. ``odometry_noise``: while ``actor_goal_noise``,
    also misread the robot's own pose (``_odometry_noise``), which ScaleBFM does
    not."""
    super().__init__(C.NJ, torch.tensor(default_state_q(), device=device))
    if actor_goal not in ACTOR_GOALS:
      raise ValueError(f"actor_goal is one of {ACTOR_GOALS}, not {actor_goal!r}")
    if actor_goal in ROBOT_FRAME_GOALS and not chassis_window:
      raise ValueError(f"actor_goal {actor_goal!r} needs chassis_window")
    if goal_modes and actor_goal not in ROBOT_FRAME_GOALS:
      raise ValueError(f"goal_modes need a robot-frame actor_goal {ROBOT_FRAME_GOALS}")
    if diff_drive and not planar_chassis:
      raise ValueError("diff_drive needs planar_chassis")
    if odometry_delay is not None and not chassis_window:
      raise ValueError("odometry_delay needs chassis_window")
    if goal_noise > 0 and actor_goal not in ROBOT_FRAME_GOALS:
      raise ValueError(f"goal_noise needs a robot-frame actor_goal {ROBOT_FRAME_GOALS}")
    self.odometry_delay = odometry_delay
    self.goal_noise = goal_noise
    self.odometry_noise = odometry_noise
    self._odometry_delay: tuple[slice, SimContext] | None = None
    self._encoder_bias: tuple[slice, SimContext] | None = None
    self.actor_goal = actor_goal
    self.critic_urr = critic_urr
    self.chassis_window = chassis_window
    self.urr_table = urr_table
    self.planar_chassis = planar_chassis
    self.diff_drive = diff_drive
    self.urr_offsets = urr_offsets(urr_body_point)
    self.goal_modes = goal_modes
    urr_width = C.URR_POSE_DIM + C.URR_VEL_DIM
    self.critic_extra_dim = 1 + ((NUM_GOAL_FRAMES + 1) * urr_width if critic_urr else 0)
    # The env's reward and failure rules (its motion command's ``world_reward`` and
    # ``world_failure``), set by bind.
    self.world_reward = False
    self.world_failure = False

  def bind(self, env: ManagerBasedRlEnv, sim_context: SimContext) -> None:
    super().bind(env, sim_context)
    robot = env.scene["robot"]
    motion_cfg = env.command_manager.get_term("motion").cfg
    self.world_reward = motion_cfg.world_reward
    self.world_failure = motion_cfg.world_failure
    if self.reward_palm_kernel and not self.world_reward:
      raise ValueError("the palm kernel (wm_palm_kernel) needs the world-frame reward")
    self._soft_joint_pos_limits = state_soft_limits(robot)
    jm = G1DJointMap(robot.joint_names)
    self._lift_cols, self._upper_cols = jm.lift, jm.upper
    columns = sim_context.find("encoder_bias")
    self._encoder_bias = None if columns is None else (columns, sim_context)
    columns = sim_context.find("odometry_delay")
    self._odometry_delay = None if columns is None else (columns, sim_context)
    terms = env.cfg.terminations
    # A rule the env leaves out never fails: its error over an infinite threshold is 0.
    self._failure_thresholds = torch.tensor(
      [
        terms[rule].params["threshold"] if rule in terms else math.inf
        for rule in FAILURE_RULES
      ],
      device=self._default_joint_pos.device,
    )
    self._torso_offset = torso_offset_xz(env.sim.mj_model)
    self._bind_motors(env.sim.mj_model, jm)
    if self.urr_table and (self.actor_goal == "urr" or self.critic_urr):
      motion_urr_table(
        env.command_manager.get_term("motion").motion, self.critic_urr, self.urr_offsets
      )

  def _bind_motors(self, model, jm: G1DJointMap) -> None:
    """What ``motor_load`` reads, as tensors: it also runs in captured updates."""
    dev = self._default_joint_pos.device
    rows = [model.actuator(f"robot/{joint}").id for joint in C.UPPER_JOINTS]
    self._motors = tuple(  # kp, kd, torque limit
      torch.tensor(values[rows], dtype=torch.float, device=dev)
      for values in (
        model.actuator_gainprm[:, 0],
        -model.actuator_biasprm[:, 2],
        model.actuator_forcerange[:, 1],
      )
    )
    self._upper_index = torch.tensor(jm.upper, device=dev)

  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """GenCoord's integration; with ``planar_chassis`` the predicted Δv_z, Δw_x,
    Δw_y are dropped, so a planar state (the plant's) stays planar: z and g_b keep
    their values, as in every collected state.

    ``diff_drive`` also drops Δv_y and sets the next v_y to zero. Dropping the delta
    alone does not hold v_y: GenCoord carries the twist into the yawed frame, so a
    chassis that drives and turns would slide sideways (by v_x * sin(dyaw) a step),
    which the plant's wheels never do (its drives only push along the heading)."""
    if self.planar_chassis:
      prediction = torch.cat(
        [
          prediction[..., :2],
          torch.zeros_like(prediction[..., 2:5]),
          prediction[..., 5:],
        ],
        dim=-1,
      )
    if self.diff_drive:  # Δv_y
      prediction = torch.cat(
        [
          prediction[..., :1],
          torch.zeros_like(prediction[..., 1:2]),
          prediction[..., 2:],
        ],
        dim=-1,
      )
    next_aux, next_rep = super().apply_prediction(
      aux_state, curr_rep_state, prediction, dt
    )
    if self.diff_drive:  # v_y, after z(1), g_b(3), v_x(1)
      next_rep = torch.cat(
        [next_rep[..., :5], torch.zeros_like(next_rep[..., 5:6]), next_rep[..., 6:]],
        dim=-1,
      )
    return next_aux, next_rep

  # ------------------------------------------------------------------
  # Proprio
  # ------------------------------------------------------------------

  def proprio_noise_bounds(
    self, num_actions: int, device: torch.device | str
  ) -> torch.Tensor:
    bounds = super().proprio_noise_bounds(num_actions, device)
    joint_pos, joint_vel = 6, 6 + self.num_joints  # [gravity, ang_vel, qj, vj, a]
    bounds[joint_pos] = C.COLUMN_POS_NOISE
    bounds[joint_vel] = C.COLUMN_VEL_NOISE
    return bounds

  def compute_wm_obs(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    joint_state: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> torch.Tensor:
    obs = super().compute_wm_obs(rep_state, aux_state, joint_state, sim_ctx)
    if self._encoder_bias is None:
      return obs
    columns, sim_context = self._encoder_bias
    bias = sim_context.denormalize(sim_ctx, columns)
    bias = torch.cat(
      [bias[..., self._lift_cols].sum(-1, keepdim=True), bias[..., self._upper_cols]],
      -1,
    )
    pad = obs.new_zeros(*obs.shape[:-1], 6)
    tail = obs.new_zeros(*obs.shape[:-1], self.num_joints)
    return obs + torch.cat([pad, bias, tail], -1)

  def compute_actor_sensor(
    self,
    rep_state: torch.Tensor,
    sim_ctx: torch.Tensor,
    aux_state: torch.Tensor | None = None,
    joint_state: torch.Tensor | None = None,
    last_action: torch.Tensor | None = None,
    sim_actor_obs: torch.Tensor | None = None,
    noisy: bool = False,
  ) -> torch.Tensor:
    if last_action is not None:
      last_action = effective_action(last_action)
    return super().compute_actor_sensor(
      rep_state,
      sim_ctx,
      aux_state=aux_state,
      joint_state=joint_state,
      last_action=last_action,
      sim_actor_obs=sim_actor_obs,
      noisy=noisy,
    )

  def motor_load(
    self, joint_state: torch.Tensor, command: torch.Tensor, sim_ctx: torch.Tensor
  ) -> torch.Tensor:
    """|torque| / limit of the 16 upper motors in ``joint_state`` under the action
    term's processed ``command``: the plant's PD law before its limit clips it, so
    above 1 where a motor saturates."""
    kp, kd, limit = self._motors
    target = command[..., : C.NUM_UPPER]
    if self._encoder_bias is not None:  # as G1DAction.process_actions
      columns, sim_context = self._encoder_bias
      bias = sim_context.denormalize(sim_ctx, columns)
      target = target - bias[..., self._upper_index]
    qj, vj = joint_state.chunk(2, dim=-1)
    return ((kp * (target - qj[..., 1:]) - kd * vj[..., 1:]) / limit).abs()

  # ------------------------------------------------------------------
  # Goal
  # ------------------------------------------------------------------

  def actor_goal_dim(self, num_goals: int) -> int:
    rel = GOAL_REL_POS_DIM + GOAL_REL_ORI_DIM
    if self.actor_goal in ROBOT_FRAME_GOALS:
      return NUM_GOAL_FRAMES * ROBOT_FRAME_PARTS * ROBOT_FRAME_DIM[self.actor_goal]
    if self.actor_goal == "joints":
      content = num_goals - 3 - rel  # wm_goal = [joints, anchor_pos, rel_pos, rel_ori]
    else:
      content = NUM_GOAL_FRAMES * C.URR_POSE_DIM
    return content + (rel if self.chassis_window else 3 + GOAL_REL_ORI_DIM)

  def actor_goal_parts(self) -> torch.Tensor | None:
    """With ``goal_modes``, the part (``C.GOAL_PARTS``) of each actor goal dim: the
    robot-frame goal is the window's frames, each its parts in turn."""
    if not self.goal_modes:
      return None
    width = ROBOT_FRAME_DIM[self.actor_goal]
    return (
      torch.arange(ROBOT_FRAME_PARTS).repeat_interleave(width).repeat(NUM_GOAL_FRAMES)
    )

  def compute_wm_goal(
    self,
    motion: MotionLoader,
    motion_times: torch.Tensor,
    aux_state: torch.Tensor,
    rep_state: torch.Tensor | None = None,
    sim_ctx: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """GenCoord's goal with the reference chassis position at ``motion_times`` in
    the robot root frame appended to the content (the goal group's
    ``anchor_pos``), so the actor sees it; noised while ``actor_goal_noise``.
    With ``actor_goal="urr"`` the actor's content is the window's keypoint poses
    in place of the joints; ``wm_goal`` keeps the joints. With ``chassis_window``
    the actor's chassis part is the whole window's ``[rel_pos, rel_ori]`` from a
    noised robot pose in place of ``[anchor_pos, rel_ori]``, and ``wm_goal`` keeps
    a clean ``anchor_pos``. The robot-frame goals (``ROBOT_FRAME_GOALS``) are the
    whole actor goal and read the robot's own joints from ``rep_state``. With
    ``odometry_delay`` the actor's robot pose is the delayed one (``sim_ctx`` holds
    each episode's delay)."""
    window = motion_goal_window(motion, motion_times)
    target_pos, target_quat = motion_anchor_window(motion, motion_times)
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    wm_goal, _ = _compiled_assemble_goal(
      window, root_pos, root_quat, target_pos, target_quat
    )
    rel = GOAL_REL_POS_DIM + GOAL_REL_ORI_DIM
    anchor_pos = wm_goal[..., -rel : -rel + 3]
    rel_part = wm_goal[..., -rel:]
    if self.chassis_window:
      # Odometry errs on the robot's own pose, so every frame's target moves with it.
      if self.odometry_delay is not None:
        root_pos, root_quat = self._odometry_pose(
          root_pos, root_quat, rep_state, sim_ctx
        )
      if self.actor_goal_noise and self.odometry_noise:
        root_pos, root_quat = _odometry_noise(root_pos, root_quat)
      chassis = torch.cat(
        _compiled_anchor_window(root_pos, root_quat, target_pos, target_quat), dim=-1
      )
    else:
      if self.actor_goal_noise and self.odometry_noise:
        anchor_pos = (
          anchor_pos + (torch.rand_like(anchor_pos) * 2 - 1) * C.ANCHOR_POS_NOISE
        )
      chassis = torch.cat([anchor_pos, rel_part[..., GOAL_REL_POS_DIM:]], dim=-1)
    wm_goal = torch.cat([window, anchor_pos, rel_part], dim=-1)
    if self.actor_goal in ROBOT_FRAME_GOALS:
      if rep_state is None:
        raise ValueError(f"actor_goal {self.actor_goal!r} needs the robot's rep_state")
      actor_goal = self._robot_frame_goal(
        motion, motion_times, root_pos, root_quat, target_pos, target_quat, rep_state
      )
      if self.actor_goal_noise and self.goal_noise > 0:
        noise = (torch.rand_like(actor_goal) * 2 - 1) * self.goal_noise
        actor_goal = actor_goal + noise
      return wm_goal, actor_goal
    content = window
    if self.actor_goal == "urr":
      idx = goal_window_indices(motion, motion_times)
      urr = self._motion_urr(motion, idx, False)[..., : C.URR_POSE_DIM]
      content = urr.reshape(idx.shape[0], -1)
    actor_goal = torch.cat([content, chassis], dim=-1)
    return wm_goal, actor_goal

  def _odometry_pose(
    self,
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    rep_state: torch.Tensor | None,
    sim_ctx: torch.Tensor | None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """The robot's pose ``odometry_delay`` control steps ago, as late odometry
    reports it: traced back along the chassis's current twist (forward speed, yaw
    rate), turning through the half-way heading. Its accelerations are limited
    (``SYSID_ACCEL`` / ``SYSID_DECEL``), so over 0.1 s this is the true past pose to
    about 1 cm and 0.03 rad. The delay is each episode's from ``sim_ctx``, without one
    (evaluation) the middle of the range."""
    if rep_state is None:
      raise ValueError("odometry_delay needs the robot's rep_state (its twist)")
    if sim_ctx is not None and self._odometry_delay is not None:
      columns, sim_context = self._odometry_delay
      steps = sim_context.denormalize(sim_ctx, columns)[..., 0].round()
    else:
      steps = root_pos.new_full(
        root_pos.shape[:-1], round(sum(self.odometry_delay) / 2)
      )
    lag = steps * self.dt
    _, _, v_b, w_b, _, _ = decompose_rep_state(rep_state)
    turn = w_b[..., 2] * lag
    halfway = quat_mul(yaw_quat_from_angle(-0.5 * turn), root_quat)
    travel = quat_apply(halfway, v_b) * lag.unsqueeze(-1)
    past_pos = root_pos - torch.cat(
      [travel[..., :2], torch.zeros_like(travel[..., 2:])], -1
    )
    return past_pos, quat_mul(yaw_quat_from_angle(-turn), root_quat)

  def _robot_frame_goal(
    self,
    motion: MotionLoader,
    motion_times: torch.Tensor,
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    target_pos: torch.Tensor,
    target_quat: torch.Tensor,
    rep_state: torch.Tensor,
  ) -> torch.Tensor:
    """ScaleBFM's per-body targets (its ``target_body_pos``, ``_pos_rel``, ``_rot``,
    ``_rot_rel``) over the goal window, every one in the robot's own (odometry
    noised) chassis frame. The parts are the chassis and the URR keypoints, each
    with its orientation (the elbows' is their link's). Per window frame and part:

      pos       the reference part's position
      pos_rel   pos minus the robot's own part's position
      rot       rot6d of the reference part's orientation
      rot_rel   rot6d of that orientation times the inverse of the robot's own

    (``"urr_robot"`` keeps ``[pos, rot]``). The robot's own chassis sits at the
    origin, so the chassis' ``pos_rel`` and ``rot_rel`` repeat its ``pos`` and
    ``rot``, as ScaleBFM's anchor's do."""
    idx = goal_window_indices(motion, motion_times)
    ref_pos, ref_quat = urr_body_frames(
      motion.fk, motion.joint_pos[idx], self.urr_offsets
    )  # (E, F, 5, ·)
    frames = target_pos.shape[1]
    base_pos, base_quat = subtract_frame_transforms(
      root_pos[:, None].expand(-1, frames, -1),
      root_quat[:, None].expand(-1, frames, -1),
      target_pos,
      target_quat,
    )  # each frame's reference chassis in the robot's frame, (E, F, 3 / 4)
    pos = torch.cat(
      [
        base_pos.unsqueeze(-2),
        base_pos.unsqueeze(-2)
        + quat_apply(base_quat.unsqueeze(-2).expand_as(ref_quat), ref_pos),
      ],
      dim=-2,
    )
    quat = torch.cat(
      [
        base_quat.unsqueeze(-2),
        quat_mul(base_quat.unsqueeze(-2).expand_as(ref_quat), ref_quat),
      ],
      dim=-2,
    )  # (E, F, ROBOT_FRAME_PARTS, ·)
    rot = quat_to_rot6d(quat)
    if self.actor_goal == "urr_robot":
      parts = torch.cat([pos, rot], dim=-1)
    else:
      qj = decompose_rep_state(rep_state)[4]
      own_pos, own_quat = urr_body_frames(motion.fk, qj, self.urr_offsets)  # (E, 5, ·)
      unit = own_quat.new_tensor([1.0, 0.0, 0.0, 0.0]).expand(qj.shape[0], 1, 4)
      own_pos = torch.cat([own_pos.new_zeros(qj.shape[0], 1, 3), own_pos], dim=-2)
      own_quat = torch.cat([unit, own_quat], dim=-2).unsqueeze(1).expand_as(quat)
      turn = quat_mul(quat, quat_inv(own_quat))
      parts = torch.cat(
        [pos, pos - own_pos.unsqueeze(1), rot, quat_to_rot6d(turn)], dim=-1
      )
    return parts.reshape(parts.shape[0], -1)

  # ------------------------------------------------------------------
  # Reward, termination, loss
  # ------------------------------------------------------------------

  def compute_wm_reward_from_reference(
    self,
    next_rep_state: torch.Tensor,
    next_aux_state: torch.Tensor,
    next_joint_state: torch.Tensor,
    action: torch.Tensor,
    last_action: torch.Tensor,
    target_body_pos_w: torch.Tensor,
    target_body_quat_w: torch.Tensor,
    target_body_lin_vel_w: torch.Tensor,
    target_body_ang_vel_w: torch.Tensor,
  ) -> torch.Tensor:
    if self.world_reward:
      return self.failure_error_and_reward(
        next_rep_state,
        next_aux_state,
        next_joint_state,
        action,
        last_action,
        target_body_pos_w,
        target_body_quat_w,
        target_body_lin_vel_w,
        target_body_ang_vel_w,
      )[1]
    return super().compute_wm_reward_from_reference(
      next_rep_state,
      next_aux_state,
      next_joint_state,
      effective_action(action),
      effective_action(last_action),
      target_body_pos_w,
      target_body_quat_w,
      target_body_lin_vel_w,
      target_body_ang_vel_w,
    )

  def normalized_failure_error(
    self,
    aux_state: torch.Tensor,
    rep_state: torch.Tensor,
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
  ) -> torch.Tensor:
    """Largest failure-rule error over its threshold (> 1: failed), the
    simulator's rules on the imagined state."""
    pos, quat, _, _ = self._bodies(aux_state, rep_state)
    return self._failure_error(aux_state, pos, quat, ref_body_pos_w, ref_body_quat_w)

  def failure_error_and_reward(
    self,
    next_rep_state: torch.Tensor,
    next_aux_state: torch.Tensor,
    next_joint_state: torch.Tensor,
    action: torch.Tensor,
    last_action: torch.Tensor,
    target_body_pos_w: torch.Tensor,
    target_body_quat_w: torch.Tensor,
    target_body_lin_vel_w: torch.Tensor,
    target_body_ang_vel_w: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """``normalized_failure_error`` and ``compute_wm_reward_from_reference`` of
    an imagined step, from one kinematics pass (the compiler does not merge two)."""
    pos, quat, lin_vel, ang_vel = self._bodies(next_aux_state, next_rep_state)
    error = self._failure_error(
      next_aux_state, pos, quat, target_body_pos_w, target_body_quat_w
    )
    if self.world_reward:
      reward = world_tracking_reward(
        pos,
        matrix_from_quat(quat),
        lin_vel,
        ang_vel,
        next_joint_state,
        effective_action(action),
        effective_action(last_action),
        target_body_pos_w,
        target_body_quat_w,
        target_body_lin_vel_w,
        target_body_ang_vel_w,
        self._soft_joint_pos_limits,
        self.dt,
        self.reward_std_scale,
        self.reward_palm_kernel,
      )
      return error, reward
    reward = tracking_reward(
      next_aux_state,
      pos,
      matrix_from_quat(quat),
      lin_vel,
      ang_vel,
      next_joint_state,
      effective_action(action),
      effective_action(last_action),
      target_body_pos_w,
      target_body_quat_w,
      target_body_lin_vel_w,
      target_body_ang_vel_w,
      self._soft_joint_pos_limits,
      self.dt,
      self.reward_std_scale,
    )
    return error, reward

  def _bodies(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """World-frame ``(pos, quat, lin_vel, ang_vel)`` of the tracked bodies, as
    ``world_frame_bodies`` before turning the quaternions into matrices."""
    _, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    return self.fk(
      root_pos,
      root_quat,
      qj,
      quat_apply(root_quat, v_b),
      quat_apply(root_quat, w_b),
      vj,
    )

  def _failure_error(
    self,
    aux_state: torch.Tensor,
    pos: torch.Tensor,
    quat: torch.Tensor,
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
  ) -> torch.Tensor:
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    errors = failure_errors(
      root_pos,
      pos,
      quat,
      root_quat,
      ref_body_pos_w,
      ref_body_quat_w,
      self._torso_offset,
      self.world_failure,
    )
    return (errors / self._failure_thresholds).amax(-1)

  def critic_extra(
    self, rep_state: torch.Tensor, motion: MotionLoader, motion_times: torch.Tensor
  ) -> torch.Tensor:
    """Column height error (robot minus reference, m), as Reproduced's critic: the
    critic otherwise barely tells a sagging column from a healthy one. With
    ``critic_urr`` then the window's reference keypoints ``[pose, twist]`` and the
    robot's own, each in its own chassis frame (the reward's re-anchored frame)."""
    _, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
    column = qj[..., :1] - motion.joint_pos[motion_times, :1]
    if not self.critic_urr:
      return column
    idx = goal_window_indices(motion, motion_times)
    ref = self._motion_urr(motion, idx, True).reshape(idx.shape[0], -1)
    pose, twist = urr_features(motion.fk, qj, vj, v_b, w_b, self.urr_offsets)
    return torch.cat([column, ref, pose, twist], dim=-1)

  def _motion_urr(
    self, motion: MotionLoader, idx: torch.Tensor, with_twist: bool
  ) -> torch.Tensor:
    """The reference keypoints at ``idx``, ``[pose, twist]`` (the pose at least)."""
    if self.urr_table:
      table = motion_urr_table(motion, self.critic_urr or with_twist, self.urr_offsets)
      return table[idx]
    return motion_urr_rows(motion, idx, with_twist, self.urr_offsets)

  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    blocks = super().loss_blocks(rep_state, aux_state)
    joint_pos, joint_vel = blocks["joint_pos"], blocks["joint_vel"]
    blocks["joint_pos"], blocks["joint_vel"] = joint_pos[..., 1:], joint_vel[..., 1:]
    blocks["column_pos"], blocks["column_vel"] = joint_pos[..., :1], joint_vel[..., :1]
    return blocks


_compiled_anchor_window = torch.compile(assemble_anchor_window)


def _odometry_noise(
  root_pos: torch.Tensor, root_quat: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """The root pose as odometry might read it: x, y and yaw off by up to
  ``ANCHOR_POS_NOISE`` and ``ANCHOR_YAW_NOISE``, uniformly."""
  u = torch.rand_like(root_pos) * 2 - 1
  offset = torch.cat(
    [u[..., :2] * C.ANCHOR_POS_NOISE, torch.zeros_like(u[..., 2:])], -1
  )
  turn = yaw_quat_from_angle(u[..., 2] * C.ANCHOR_YAW_NOISE)
  return root_pos + offset, quat_mul(turn, root_quat)
