"""The G1-D's alignment with the simulation platform and the real robot: its
self-collision, the actor's goal from late odometry and its ScaleBFM-style noise."""

from __future__ import annotations

import math
import re
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from supermimic.g1d import constants as C
from supermimic.g1d.env_cfg import yaw_quat_from_angle
from supermimic.g1d.representation import G1DRepresentation
from supermimic.g1d.robot import (
  COLLISION_GEOMS,
  SELF_COLLISION_EXCLUDES,
  load_spec,
)
from supermimic.sim_context import OdometryDelaySpec, SimContext
from tests.test_g1d_urr_goal import _motion, _robot_state

# The platform's (and Unitree's) ranges, where g1d.xml's are narrower.
PLATFORM_RANGES = {
  "left_shoulder_pitch_joint": (-3.0892, 2.6704),
  "right_shoulder_pitch_joint": (-3.0892, 2.6704),
  "left_shoulder_roll_joint": (-1.5882, 2.2515),
  "right_shoulder_roll_joint": (-2.2515, 1.5882),
  "left_shoulder_yaw_joint": (-2.618, 2.618),
  "right_shoulder_yaw_joint": (-2.618, 2.618),
  "left_elbow_joint": (-1.0472, 2.0944),
  "right_elbow_joint": (-1.0472, 2.0944),
}


@pytest.mark.parametrize("hands", ["dex3", "wuji_glove", "platform_wuji_glove"])
def test_self_collision_leaves_the_default_pose_untouched(hands):
  spec = load_spec(None, hands)
  pattern = re.compile(COLLISION_GEOMS)
  for g in spec.geoms:
    if pattern.fullmatch(g.name or ""):
      g.contype, g.conaffinity = 1, 1
  model = spec.compile()
  assert model.nexclude == len(SELF_COLLISION_EXCLUDES)
  data = mujoco.MjData(model)
  for name, q in C.DEFAULT_JOINT_POS.items():
    for j in range(model.njnt):
      if re.fullmatch(name, model.joint(j).name):
        data.qpos[model.jnt_qposadr[j]] = q
  mujoco.mj_forward(model, data)
  assert data.ncon == 0


def test_platform_wuji_glove_is_wuji_glove_with_colliding_hands_and_platform_ranges():
  rigid = load_spec(None, "wuji_glove").compile()
  platform = load_spec(None, "platform_wuji_glove").compile()
  assert [rigid.body(b).name for b in range(rigid.nbody)] == [
    platform.body(b).name for b in range(platform.nbody)
  ]
  for attr in ("body_pos", "body_quat", "body_mass", "body_ipos", "body_inertia"):
    assert np.allclose(getattr(rigid, attr), getattr(platform, attr), atol=1e-6), attr
  for j in range(rigid.njnt):
    name = rigid.joint(j).name
    expected = PLATFORM_RANGES.get(name, rigid.jnt_range[j])
    assert np.allclose(platform.joint(name).range, expected), name
  hand = re.compile(r"(left|right)_hand_palm_link_col_[0-5]")
  names = {platform.geom(g).name for g in range(platform.ngeom)}
  assert names - {rigid.geom(g).name for g in range(rigid.ngeom)} == {
    n for n in names if hand.fullmatch(n)
  }
  capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
  for side, y in (("left", 1), ("right", -1)):
    # In the wrist yaw link's frame: the palm box from past the flange to the
    # knuckles, then a capsule along each straight finger, thumb to pinky.
    offset = np.array([0.0415, 0.003 * y, 0.0])
    palm = platform.geom(f"{side}_hand_palm_link_col_0")
    assert palm.type[0] == mujoco.mjtGeom.mjGEOM_BOX
    lo, hi = palm.pos + offset - palm.size, palm.pos + offset + palm.size
    assert 0.08 < lo[0] < 0.09 and 0.16 < hi[0] < 0.17
    assert np.all(2 * palm.size < [0.085, 0.035, 0.09])
    tips = []
    for i in range(1, 6):
      g = platform.geom(f"{side}_hand_palm_link_col_{i}")
      assert g.type[0] == capsule and 0.010 < g.size[0] < 0.014
      rot = np.zeros(9)
      mujoco.mju_quat2Mat(rot, g.quat)
      ends = g.pos + np.outer([-1, 1], rot[2::3] * g.size[1]) + offset
      tips.append(ends[np.argmax(ends[:, 0])])
    thumb, *fingers = np.array(tips)
    assert thumb[2] > 0.09 and all(0.22 < f[0] < 0.26 for f in fingers)
    # Index to pinky across the palm.
    assert all(np.diff([f[2] for f in fingers]) < 0)


def _rep(**kwargs) -> G1DRepresentation:
  rep = G1DRepresentation(
    "cpu", actor_goal="urr_robot_rel", chassis_window=True, **kwargs
  )
  rep.actor_goal_noise = False
  rep.dt = 0.02
  return rep


def _moving(rep_state: torch.Tensor, forward: float, yaw_rate: float) -> torch.Tensor:
  """``rep_state`` with the chassis at (forward, yaw rate) in its own frame."""
  rep_state = rep_state.clone()
  rep_state[:, 4:7] = torch.tensor([forward, 0.0, 0.0])
  rep_state[:, 7:10] = torch.tensor([0.0, 0.0, yaw_rate])
  return rep_state


def test_odometry_pose_traces_the_chassis_back_along_its_arc():
  motion = _motion()
  times = torch.tensor([0, 25, 64])
  aux, rep_state = _robot_state(motion, times)
  rep_state = _moving(rep_state, 1.0, 0.5)
  rep = _rep(odometry_delay=(4, 6))
  pos, quat = aux[:, :3], aux[:, 3:7]
  past_pos, past_quat = rep._odometry_pose(pos, quat, rep_state, None)
  # The middle of the range, 5 steps: the arc of radius v / w back over 0.1 s.
  lag, v, w = 0.1, 1.0, 0.5
  yaw = 2 * torch.atan2(quat[:, 3], quat[:, 0])
  past_yaw = yaw - w * lag
  chord = 2 * v / w * math.sin(w * lag / 2)
  heading = yaw - w * lag / 2
  want = pos - chord * torch.stack(
    [heading.cos(), heading.sin(), torch.zeros_like(heading)], -1
  )
  torch.testing.assert_close(past_pos, want, atol=1e-4, rtol=0)
  torch.testing.assert_close(
    past_quat, yaw_quat_from_angle(past_yaw), atol=1e-5, rtol=0
  )


def test_odometry_delay_is_each_episodes_from_the_sim_context():
  motion = _motion()
  times = torch.tensor([0, 25, 64])
  aux, rep_state = _robot_state(motion, times)
  rep_state = _moving(rep_state, 0.8, 0.0)
  rep = _rep(odometry_delay=(4, 6))
  rep._odometry_delay = (slice(0, 1), SimContext([], [(4.0, 6.0)]))
  steps = torch.tensor([4.0, 5.0, 6.0])
  sim_ctx = ((steps - 5.0) / 1.0).unsqueeze(-1)  # normalized
  past_pos, _ = rep._odometry_pose(aux[:, :3], aux[:, 3:7], rep_state, sim_ctx)
  travelled = (aux[:, :3] - past_pos).norm(dim=-1)
  torch.testing.assert_close(travelled, 0.8 * 0.02 * steps, atol=1e-5, rtol=0)
  # The goal follows: a standing robot's goal does not move, a moving one's does.
  still = _rep(odometry_delay=(4, 6)).compute_wm_goal(motion, times, aux, rep_state)
  plain = _rep().compute_wm_goal(motion, times, aux, rep_state)
  torch.testing.assert_close(still[0], plain[0])  # the world model's goal is clean
  assert (still[1] - plain[1]).abs().amax() > 1e-3
  standing = _moving(rep_state, 0.0, 0.0)
  torch.testing.assert_close(
    _rep(odometry_delay=(4, 6)).compute_wm_goal(motion, times, aux, standing)[1],
    _rep().compute_wm_goal(motion, times, aux, standing)[1],
  )


def test_goal_noise_is_bounded_and_only_the_actors():
  motion = _motion()
  times = torch.tensor([0, 25, 29, 30, 64, 99])
  aux, rep_state = _robot_state(motion, times)
  clean, noisy = _rep(), _rep(goal_noise=0.05)
  clean.actor_goal_noise = noisy.actor_goal_noise = True
  torch.manual_seed(0)
  wm, plain = clean.compute_wm_goal(motion, times, aux, rep_state)
  torch.manual_seed(0)  # the same odometry noise, then the goal noise
  wm_noisy, goal = noisy.compute_wm_goal(motion, times, aux, rep_state)
  torch.testing.assert_close(wm_noisy, wm)
  diff = goal - plain
  assert diff.abs().amax() <= 0.05 + 1e-6
  assert diff.abs().mean() > 0.02  # uniform on +-0.05: mean 0.025
  noisy.actor_goal_noise = False  # evaluation
  clean.actor_goal_noise = False
  torch.testing.assert_close(
    noisy.compute_wm_goal(motion, times, aux, rep_state)[1],
    clean.compute_wm_goal(motion, times, aux, rep_state)[1],
  )


def test_without_odometry_noise_only_the_goal_noise_is_left():
  motion = _motion()
  times = torch.tensor([0, 25, 29, 30, 64, 99])
  aux, rep_state = _robot_state(motion, times)
  exact, misread = _rep(odometry_noise=False), _rep()
  noisy = _rep(odometry_noise=False, goal_noise=0.05)
  clean = exact.compute_wm_goal(motion, times, aux, rep_state)[1]
  exact.actor_goal_noise = misread.actor_goal_noise = noisy.actor_goal_noise = True
  goals = [
    r.compute_wm_goal(motion, times, aux, rep_state)[1] for r in (exact, misread, noisy)
  ]
  torch.testing.assert_close(goals[0], clean, rtol=0, atol=0)
  assert (goals[1] - clean).abs().amax() > 0.01
  assert 0.02 < (goals[2] - clean).abs().mean() < 0.03  # uniform on +-0.05: 0.025
  assert (goals[2] - clean).abs().amax() <= 0.05 + 1e-6


def test_goal_noise_and_odometry_delay_need_their_goals():
  with pytest.raises(ValueError, match="goal_noise"):
    G1DRepresentation("cpu", goal_noise=0.05)
  with pytest.raises(ValueError, match="odometry_delay"):
    G1DRepresentation("cpu", odometry_delay=(4, 6))


def test_odometry_delay_spec_reads_the_commands_delays():
  delays = torch.tensor([4.0, 6.0, 5.0])
  env = SimpleNamespace(
    cfg=SimpleNamespace(
      events={"odometry_delay": SimpleNamespace(params={"steps": (4, 6)})}
    ),
    command_manager=SimpleNamespace(
      get_term=lambda name: SimpleNamespace(odometry_delay=delays)
    ),
  )
  spec = OdometryDelaySpec()
  assert spec.bind(env) == [(4.0, 6.0)]
  torch.testing.assert_close(spec.read(env), delays.unsqueeze(-1))
