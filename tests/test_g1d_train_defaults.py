"""The G1-D trains on proprio with a 10-frame history, the planar diff-drive chassis,
narrow reward kernels, an averaged actor, the next 10 goal frames, ScaleBFM's robot-frame
goal in the full / three-point modes, a critic that reads the URR keypoints, the
simulation platform's robot (its Wuji glove hands, self-collision, the real robot's body
sysid, late odometry, a noised goal) and an actor without the column velocity, the
stiff chassis and the world-frame reward unless told otherwise."""

from __future__ import annotations

import pytest

from supermimic.g1d.env_cfg import g1d_env_cfg
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg
from supermimic.scripts.train import (
  apply_g1d_defaults,
  apply_g1d_end_effector_defaults,
  apply_g1d_env_defaults,
  apply_g1d_practice_defaults,
)


def test_g1d_defaults_fill_in_proprio_and_history():
  cfg = SuperMimicRunnerCfg()
  apply_g1d_defaults(cfg, [])
  assert (cfg.representation, cfg.actor_obs, cfg.history_length) == (
    "g1d",
    "proprio",
    10,
  )


def test_g1d_keeps_an_explicit_history():
  cfg = SuperMimicRunnerCfg(history_length=1)
  apply_g1d_defaults(cfg, ["--runner.history-length", "1"])
  assert cfg.history_length == 1
  cfg = SuperMimicRunnerCfg(history_length=5)
  apply_g1d_defaults(cfg, ["--runner.history_length=5"])
  assert cfg.history_length == 5


@pytest.mark.parametrize(
  "args", [["--runner.actor-obs", "rep_state"], ["--runner.actor_obs=rep_state"]]
)
def test_g1d_refuses_the_true_state(args):
  with pytest.raises(ValueError, match="proprio"):
    apply_g1d_defaults(SuperMimicRunnerCfg(), args)


def test_g1d_defaults_turn_on_the_planar_diff_drive_chassis():
  cfg = SuperMimicRunnerCfg()
  apply_g1d_defaults(cfg, [])
  assert (cfg.g1d_planar_chassis, cfg.g1d_diff_drive) == (True, True)


@pytest.mark.parametrize(
  ("args", "expected"),
  [
    (["--runner.g1d-diff-drive", "False"], (True, False)),
    (["--runner.g1d_diff_drive=False"], (True, False)),
    (["--runner.g1d-planar-chassis", "False"], (False, False)),
    (["--runner.g1d_planar_chassis=False"], (False, False)),
  ],
)
def test_g1d_keeps_an_explicit_chassis_choice(args, expected):
  cfg = SuperMimicRunnerCfg()  # tyro has parsed the explicit False into the cfg
  apply_g1d_defaults(cfg, args)
  assert (cfg.g1d_planar_chassis, cfg.g1d_diff_drive) == expected


def _platform_settings(cfg: SuperMimicRunnerCfg) -> tuple:
  return (
    cfg.g1d_hands,
    cfg.g1d_actor_column_vel,
    cfg.g1d_self_collision,
    cfg.g1d_body_sysid,
    cfg.g1d_chassis_exact_lag,
    cfg.g1d_waist_vel_limit,
    tuple(cfg.g1d_odometry_delay),
    cfg.g1d_goal_noise,
  )


def test_g1d_defaults_train_the_platform_robot():
  cfg = SuperMimicRunnerCfg()
  apply_g1d_defaults(cfg, [])
  assert _platform_settings(cfg) == (
    "platform_wuji_glove",
    False,
    True,
    True,
    True,
    5.0,
    (4, 6),
    0.05,
  )


@pytest.mark.parametrize(
  "args",
  [
    [
      "--runner.g1d-hands",
      "sharpa_wave",
      "--runner.g1d-self-collision",
      "False",
      "--runner.g1d-body-sysid",
      "False",
      "--runner.g1d-waist-vel-limit",
      "0",
      "--runner.g1d-odometry-delay",
      "(0,0)",
      "--runner.g1d-goal-noise",
      "0",
    ],
    [
      "--runner.g1d_hands=sharpa_wave",
      "--runner.g1d_self_collision=False",
      "--runner.g1d_body_sysid=False",
      "--runner.g1d_waist_vel_limit=0",
      "--runner.g1d_odometry_delay=(0,0)",
      "--runner.g1d_goal_noise=0",
    ],
  ],
)
def test_g1d_keeps_the_explicit_sharpa_wave_recipe(args):
  """``g1d-v0.2.0``'s recipe; off the body sysid, the chassis lag is not exact."""
  cfg = SuperMimicRunnerCfg(g1d_hands="sharpa_wave")  # as tyro parses the args
  apply_g1d_defaults(cfg, args)
  assert _platform_settings(cfg) == (
    "sharpa_wave",
    False,
    False,
    False,
    False,
    0.0,
    (0, 0),
    0.0,
  )


def test_g1d_noises_and_delays_only_a_robot_frame_goal():
  cfg = SuperMimicRunnerCfg()  # the joints goal: no chassis window
  apply_g1d_defaults(cfg, ["--runner.g1d-actor-goal", "joints"])
  assert (cfg.g1d_goal_noise, tuple(cfg.g1d_odometry_delay)) == (0.0, (0, 0))


@pytest.mark.parametrize(
  "args",
  [
    ["--runner.g1d-hands", "dex3", "--runner.g1d-actor-column-vel", "True"],
    ["--runner.g1d_hands=dex3", "--runner.g1d_actor_column_vel=True"],
  ],
)
def test_g1d_keeps_explicit_dex3_hands_and_column_velocity(args):
  cfg = SuperMimicRunnerCfg()  # tyro has parsed the explicit values into the cfg
  apply_g1d_defaults(cfg, args)
  assert (cfg.g1d_hands, cfg.g1d_actor_column_vel) == ("dex3", True)


def test_g1d_defaults_turn_on_the_narrow_kernels_and_the_actor_ema():
  cfg = SuperMimicRunnerCfg()
  apply_g1d_defaults(cfg, [])
  assert (cfg.wm_reward_std_scale, cfg.policy.actor_ema) == (0.35, 0.995)


@pytest.mark.parametrize(
  "args",
  [
    ["--runner.wm-reward-std-scale", "1.0", "--runner.policy.actor-ema", "0.0"],
    ["--runner.wm_reward_std_scale=1.0", "--runner.policy.actor_ema=0.0"],
  ],
)
def test_g1d_keeps_explicit_wide_kernels_and_no_ema(args):
  cfg = SuperMimicRunnerCfg()  # tyro has parsed the explicit values into the cfg
  apply_g1d_defaults(cfg, args)
  assert (cfg.wm_reward_std_scale, cfg.policy.actor_ema) == (1.0, 0.0)


def test_g1d_defaults_look_at_the_next_ten_frames():
  cfg = SuperMimicRunnerCfg()
  apply_g1d_defaults(cfg, [])
  assert cfg.goal_frame_stride == 1


@pytest.mark.parametrize(
  "args", [["--runner.goal-frame-stride", "5"], ["--runner.goal_frame_stride=5"]]
)
def test_g1d_keeps_an_explicit_goal_frame_stride(args):
  cfg = SuperMimicRunnerCfg()  # tyro has parsed the explicit 5 into the cfg
  apply_g1d_defaults(cfg, args)
  assert cfg.goal_frame_stride == 5


def test_g1d_defaults_set_the_robot_frame_goal_in_two_modes():
  cfg = SuperMimicRunnerCfg()
  apply_g1d_defaults(cfg, [])
  assert cfg.g1d_actor_goal == "urr_robot_rel"
  assert cfg.g1d_chassis_window
  assert cfg.g1d_goal_modes == {"full": 0.6, "three_point": 0.4}
  assert cfg.g1d_critic_urr
  assert not cfg.g1d_urr_table


def test_g1d_keeps_an_explicit_goal_and_its_settings():
  cfg = SuperMimicRunnerCfg(g1d_goal_modes={"full": 0.5, "two_point": 0.5})
  apply_g1d_defaults(
    cfg, ["--runner.g1d-goal-modes", "{'full': 0.5, 'two_point': 0.5}"]
  )
  assert cfg.g1d_goal_modes == {"full": 0.5, "two_point": 0.5}
  cfg = SuperMimicRunnerCfg(g1d_actor_goal="urr")  # the keypoints, no window or modes
  apply_g1d_defaults(cfg, ["--runner.g1d-actor-goal", "urr"])
  assert (cfg.g1d_actor_goal, cfg.g1d_chassis_window, cfg.g1d_goal_modes) == (
    "urr",
    False,
    {},
  )
  cfg = SuperMimicRunnerCfg(g1d_urr_table=True)
  apply_g1d_defaults(
    cfg, ["--runner.g1d_urr_table=True", "--runner.g1d-critic-urr", "False"]
  )
  assert (cfg.g1d_urr_table, cfg.g1d_critic_urr) == (True, False)


def test_g1d_env_defaults_stiffen_the_chassis_and_score_in_the_world_frame():
  env = g1d_env_cfg()
  apply_g1d_env_defaults(env, [])
  assert env.actions["joint_pos"].stiff_chassis
  assert env.commands["motion"].world_reward


def test_g1d_keeps_an_explicit_plant_and_reward():
  env = g1d_env_cfg()  # tyro has parsed the explicit False into the cfg
  apply_g1d_env_defaults(
    env,
    [
      "--env.actions.joint-pos.stiff-chassis",
      "False",
      "--env.commands.motion.world_reward=False",
    ],
  )
  assert not env.actions["joint_pos"].stiff_chassis
  assert not env.commands["motion"].world_reward


def test_g1d_defaults_train_the_wrist_payload_and_the_palm_kernel():
  cfg, env = SuperMimicRunnerCfg(), g1d_env_cfg()
  apply_g1d_env_defaults(env, [])
  apply_g1d_end_effector_defaults(cfg, env, [])
  assert (cfg.g1d_wrist_payload, cfg.wm_palm_kernel) == (2.0, 0.5)


def test_g1d_keeps_explicit_end_effector_settings():
  cfg, env = SuperMimicRunnerCfg(), g1d_env_cfg()
  apply_g1d_env_defaults(env, [])
  apply_g1d_end_effector_defaults(
    cfg, env, ["--runner.g1d-wrist-payload", "0", "--runner.wm_palm_kernel=0"]
  )
  assert (cfg.g1d_wrist_payload, cfg.wm_palm_kernel) == (0.0, 0.0)
  # The palm kernel needs the world-frame reward: off when the command line drops it.
  cfg, env = SuperMimicRunnerCfg(), g1d_env_cfg()
  apply_g1d_env_defaults(env, ["--env.commands.motion.world-reward", "False"])
  apply_g1d_end_effector_defaults(cfg, env, [])
  assert (cfg.g1d_wrist_payload, cfg.wm_palm_kernel) == (2.0, 0.0)


def _practice(args: list[str]) -> tuple:
  cfg, env = SuperMimicRunnerCfg(), g1d_env_cfg()
  apply_g1d_defaults(cfg, args)
  apply_g1d_practice_defaults(cfg, env, args)
  p = cfg.mimicnow
  return (
    p.failure_resets,
    p.screening,
    cfg.sampling_mode,
    env.episode_length_s,
    cfg.policy.torque_weight,
  )


def test_g1d_defaults_practise_failures_and_charge_torque():
  assert _practice([]) == (True, True, "uniform", 20.0, 0.1)


@pytest.mark.parametrize(
  ("args", "expected"),
  [
    # Without the failure resets, the resets of the recipe before.
    (
      ["--runner.mimicnow.failure-resets", "False"],
      (False, False, "return", 10.0, 0.1),
    ),
    (["--runner.mimicnow.screening=False"], (True, False, "uniform", 20.0, 0.1)),
    (["--runner.sampling-mode", "return"], (True, True, "return", 20.0, 0.1)),
    (["--env.episode-length-s", "10"], (True, True, "uniform", 10.0, 0.1)),
    (["--runner.policy.torque_weight=0"], (True, True, "uniform", 20.0, 0.0)),
    # The practice needs the body sysid.
    (["--runner.g1d-body-sysid", "False"], (False, False, "return", 10.0, 0.1)),
  ],
)
def test_g1d_keeps_an_explicit_practice(args, expected):
  assert _practice(args) == expected


def test_g1d_odometry_noise_is_a_switch_the_defaults_leave_alone():
  for noise in (True, False):
    cfg = SuperMimicRunnerCfg(g1d_odometry_noise=noise)
    apply_g1d_defaults(cfg, [])
    assert cfg.g1d_odometry_noise is noise
