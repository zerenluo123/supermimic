"""Script to train World Model using SuperMimicRunner."""

from __future__ import annotations

import os
from dataclasses import dataclass

from supermimic.utils.distributed import pin_local_gpu

pin_local_gpu()  # under torchrun, before anything initializes CUDA

import mjlab.tasks  # noqa: E402, F401
import tyro  # noqa: E402
from mjlab.envs import ManagerBasedRlEnvCfg  # noqa: E402
from mjlab.tasks.registry import list_tasks, load_env_cfg  # noqa: E402

import supermimic.tasks  # noqa: E402, F401
from supermimic.g1d.env_cfg import (  # noqa: E402
  add_wrist_payload,
  apply_failure_rule,
  apply_reward_rule,
  use_body_sysid,
  use_hands,
  use_odometry_delay,
  use_practice_end,
  use_self_collision,
)
from supermimic.g1d.representation import ROBOT_FRAME_GOALS  # noqa: E402
from supermimic.representations import set_goal_frame_stride  # noqa: E402
from supermimic.runners.supermimic_runner import (  # noqa: E402
  SuperMimicRunner,
  SuperMimicRunnerCfg,
)
from supermimic.scripts.train_utils import (  # noqa: E402
  create_env,
  download_registry_motions,
  setup_device,
)
from supermimic.utils.distributed import finalize, init_distributed  # noqa: E402


@dataclass
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  runner: SuperMimicRunnerCfg

  # Experiment & Environment
  num_envs: int = 4096
  device: str | None = None
  registry_name: str | None = "supermimic/wandb-registry-motions/lafan_run1_subject5"
  motion_file: str | None = None
  scale_lr_with_world: bool = True
  """Under torchrun with N ranks, multiply the learning rates by sqrt(N) (the
  averaged gradient of N times the data is less noisy)."""

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id, play=False)
    return TrainConfig(
      env=env_cfg,
      runner=SuperMimicRunnerCfg(),
    )


def _passed(args: list[str], flag: str) -> bool:
  """``flag`` (``--a.b-c``) is on the command line, in either spelling."""
  spellings = {flag, flag.replace("-", "_").replace("__", "--", 1)}
  return any(a.split("=", 1)[0] in spellings for a in args)


def apply_g1d_defaults(runner: SuperMimicRunnerCfg, args: list[str]) -> None:
  """The G1-D trains the deployable actor: proprio with a 10-frame history, never
  the true state, on a world model whose chassis moves as the plant's: in the plane
  and never sideways (``g1d_planar_chassis``, ``g1d_diff_drive``), with PartyMimic's
  narrow world-model reward kernels (``wm_reward_std_scale`` 0.35), an averaged
  actor (``policy.actor_ema`` 0.995) and PartyMimic's goal window, the next 10 frames
  (``goal_frame_stride`` 1). Its goal is ScaleBFM's per-body targets in the robot's
  chassis frame (``g1d_actor_goal`` ``urr_robot_rel``, so ``g1d_chassis_window``)
  in two modes, whole body 0.6 and three points 0.4 (``g1d_goal_modes``); the critic
  also reads the URR keypoints (``g1d_critic_urr``), computed on use rather than
  tabulated (``g1d_urr_table`` False), as a 1349 h library's table does not fit.
  It is the simulation platform's robot: its Wuji glove hands as one model
  (``g1d_hands`` ``platform_wuji_glove``), whose geoms collide
  (``g1d_self_collision``), on the real robot's body sysid (``g1d_body_sysid``)
  with the chassis lag stepped exactly (``g1d_chassis_exact_lag``) and the
  platform's waist speed limit (``g1d_waist_vel_limit`` 5 rad/s). Its actor does
  not read the column velocity (``g1d_actor_column_vel`` False), builds its goal
  from odometry 4-6 control steps late (``g1d_odometry_delay``) and reads a
  robot-frame goal noised as ScaleBFM's (``g1d_goal_noise`` 0.05).
  Fills in what the command line leaves at the G1 defaults and refuses
  ``--runner.actor-obs rep_state``."""
  if runner.representation == "gencoord":
    runner.representation = "g1d"
    print("[INFO] Auto-detected g1d representation from task_id")
  if runner.actor_obs == "rep_state":
    if _passed(args, "--runner.actor-obs"):
      raise ValueError(
        "--runner.actor-obs rep_state feeds the G1-D actor the true, noise-free "
        "state, which the robot does not have; train it on proprio"
      )
    runner.actor_obs = "proprio"
    print("[INFO] G1-D actor obs: proprio")
  if runner.history_length == 1 and not _passed(args, "--runner.history-length"):
    runner.history_length = 10
    print("[INFO] G1-D actor history: 10 frames")
  if not runner.g1d_planar_chassis and not _passed(args, "--runner.g1d-planar-chassis"):
    runner.g1d_planar_chassis = True
    print("[INFO] G1-D world model: planar chassis")
  if (
    runner.g1d_planar_chassis
    and not runner.g1d_diff_drive
    and not _passed(args, "--runner.g1d-diff-drive")
  ):
    runner.g1d_diff_drive = True
    print("[INFO] G1-D world model: differential-drive chassis")
  if runner.wm_reward_std_scale == 1.0 and not _passed(
    args, "--runner.wm-reward-std-scale"
  ):
    runner.wm_reward_std_scale = 0.35
    print("[INFO] G1-D world-model reward: position/orientation kernels x0.35")
  if runner.policy.actor_ema == 0.0 and not _passed(args, "--runner.policy.actor-ema"):
    runner.policy.actor_ema = 0.995
    print("[INFO] G1-D actor: EMA 0.995")
  if runner.goal_frame_stride == 5 and not _passed(args, "--runner.goal-frame-stride"):
    runner.goal_frame_stride = 1
    print("[INFO] G1-D goal window: the next 10 frames (stride 1)")
  if runner.g1d_actor_goal == "joints" and not _passed(args, "--runner.g1d-actor-goal"):
    runner.g1d_actor_goal = "urr_robot_rel"
    print("[INFO] G1-D actor goal: urr_robot_rel")
  if runner.g1d_actor_goal in ROBOT_FRAME_GOALS:
    if not runner.g1d_chassis_window and not _passed(
      args, "--runner.g1d-chassis-window"
    ):
      runner.g1d_chassis_window = True
      print("[INFO] G1-D actor goal: every window frame's chassis")
    if not runner.g1d_goal_modes and not _passed(args, "--runner.g1d-goal-modes"):
      runner.g1d_goal_modes = {"full": 0.6, "three_point": 0.4}
      print("[INFO] G1-D goal modes: full 0.6, three_point 0.4")
    if runner.g1d_goal_noise == 0.0 and not _passed(args, "--runner.g1d-goal-noise"):
      runner.g1d_goal_noise = 0.05
  if (
    runner.g1d_chassis_window
    and not any(runner.g1d_odometry_delay)
    and not _passed(args, "--runner.g1d-odometry-delay")
  ):
    runner.g1d_odometry_delay = (4, 6)
  if not runner.g1d_critic_urr and not _passed(args, "--runner.g1d-critic-urr"):
    runner.g1d_critic_urr = True
    print("[INFO] G1-D critic: URR keypoints")
  if runner.g1d_urr_table and not _passed(args, "--runner.g1d-urr-table"):
    runner.g1d_urr_table = False
    print("[INFO] G1-D URR keypoints: computed on use")
  if runner.g1d_hands == "dex3" and not _passed(args, "--runner.g1d-hands"):
    runner.g1d_hands = "platform_wuji_glove"
  if runner.g1d_actor_column_vel and not _passed(args, "--runner.g1d-actor-column-vel"):
    runner.g1d_actor_column_vel = False
    print("[INFO] G1-D actor: without the column velocity")
  if not runner.g1d_self_collision and not _passed(args, "--runner.g1d-self-collision"):
    runner.g1d_self_collision = True
  if not runner.g1d_body_sysid and not _passed(args, "--runner.g1d-body-sysid"):
    runner.g1d_body_sysid = True
  if (
    runner.g1d_body_sysid
    and not runner.g1d_chassis_exact_lag
    and not _passed(args, "--runner.g1d-chassis-exact-lag")
  ):
    runner.g1d_chassis_exact_lag = True
  if runner.g1d_waist_vel_limit == 0.0 and not _passed(
    args, "--runner.g1d-waist-vel-limit"
  ):
    runner.g1d_waist_vel_limit = 5.0


def apply_g1d_env_defaults(env: ManagerBasedRlEnvCfg, args: list[str]) -> None:
  """The G1-D trains on the stiff, traction-limited chassis drives
  (``stiff_chassis``) and scores every body in the world frame, as ScaleBFM
  (``world_reward``), unless the command line sets them. Call before
  ``apply_reward_rule``."""
  joint_pos = env.actions["joint_pos"]
  if not joint_pos.stiff_chassis and not _passed(
    args, "--env.actions.joint-pos.stiff-chassis"
  ):
    joint_pos.stiff_chassis = True
    print("[INFO] G1-D plant: stiff chassis drives")
  motion = env.commands["motion"]
  if not motion.world_reward and not _passed(
    args, "--env.commands.motion.world-reward"
  ):
    motion.world_reward = True
    print("[INFO] G1-D reward: every body in the world frame")


def apply_g1d_end_effector_defaults(
  runner: SuperMimicRunnerCfg, env: ManagerBasedRlEnvCfg, args: list[str]
) -> None:
  """The G1-D trains PartyMimic's end-effector terms: the hidden wrist payload up
  to 2 kg (``g1d_wrist_payload``) and, on the world-frame reward, the palm kernel
  of weight 0.5 (``wm_palm_kernel``), unless the command line sets them. Call after
  ``apply_g1d_env_defaults``."""
  if runner.g1d_wrist_payload == 0.0 and not _passed(
    args, "--runner.g1d-wrist-payload"
  ):
    runner.g1d_wrist_payload = 2.0
  if (
    runner.wm_palm_kernel == 0.0
    and env.commands["motion"].world_reward
    and not _passed(args, "--runner.wm-palm-kernel")
  ):
    runner.wm_palm_kernel = 0.5
    print("[INFO] G1-D world-model reward: palm kernel 0.5")


def apply_g1d_practice_defaults(
  runner: SuperMimicRunnerCfg, env: ManagerBasedRlEnvCfg, args: list[str]
) -> None:
  """The G1-D practises the segments where its policy fails, as MimicNow does
  (``mimicnow.failure_resets``): among them those the world model finds
  (``mimicnow.screening``), the rest of the library drawn uniformly
  (``sampling_mode``), in episodes of up to 20 s. Its actor pays for motor torque near
  the limit (``policy.torque_weight`` 0.1). Unless the command line sets them; without
  the failure resets the other three of the practice stay as they were. The practice
  needs the body sysid and the goal modes. Call after ``apply_g1d_defaults``."""
  practice = runner.mimicnow
  if (
    runner.g1d_body_sysid
    and runner.g1d_goal_modes
    and not practice.failure_resets
    and not _passed(args, "--runner.mimicnow.failure-resets")
  ):
    practice.failure_resets = True
  if practice.failure_resets:
    if not practice.screening and not _passed(args, "--runner.mimicnow.screening"):
      practice.screening = True
    if runner.sampling_mode == "return" and not _passed(args, "--runner.sampling-mode"):
      runner.sampling_mode = "uniform"
    if not _passed(args, "--env.episode-length-s"):
      env.episode_length_s = 20.0
  if runner.policy.torque_weight == 0.0 and not _passed(
    args, "--runner.policy.torque-weight"
  ):
    runner.policy.torque_weight = 0.1
  print(
    f"[INFO] G1-D practice of failures: {practice.failure_resets}, screening: "
    f"{practice.screening}, episodes: {env.episode_length_s:g} s, torque cost: "
    f"{runner.policy.torque_weight:g}"
  )


def main() -> None:
  # Parse first argument to choose the task.
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    config=mjlab.TYRO_FLAGS,
  )

  device = setup_device(args.device)
  rank, world = init_distributed()
  if world > 1:
    if args.env.seed is not None:
      args.env.seed += rank
    if args.scale_lr_with_world:
      args.runner.wm.lr *= world**0.5
      args.runner.policy.lr *= world**0.5
    print(
      f"[INFO] Rank {rank}/{world}: wm lr {args.runner.wm.lr:g}, "
      f"policy lr {args.runner.policy.lr:g}, env seed {args.env.seed}"
    )
  print(f"[INFO] Loading environment: {chosen_task}")

  if args.motion_file:
    # Local motions handed straight to MotionLoader (globs/concatenates).
    if "," in args.motion_file:
      args.env.commands["motion"].motion_file = [
        os.path.expanduser(p.strip()) for p in args.motion_file.split(",")
      ]
    else:
      args.env.commands["motion"].motion_file = os.path.expanduser(args.motion_file)
    args.registry_name = None  # avoid linking a stale registry artifact for lineage
    print(f"[INFO] Using local motion file: {args.motion_file}")
  else:
    motion_file = download_registry_motions(args.registry_name)
    if motion_file is not None:
      args.env.commands["motion"].motion_file = motion_file

  # Auto-detect representation from task_id if not explicitly set
  if "MaxCoord" in chosen_task and args.runner.representation == "gencoord":
    args.runner.representation = "maxcoord"
    print("[INFO] Auto-detected maxcoord representation from task_id")
  if chosen_task.endswith("-G1D"):
    apply_g1d_defaults(args.runner, remaining_args)
    apply_g1d_env_defaults(args.env, remaining_args)
    apply_g1d_end_effector_defaults(args.runner, args.env, remaining_args)
    apply_g1d_practice_defaults(args.runner, args.env, remaining_args)
    apply_reward_rule(args.env)
    apply_failure_rule(args.env)
    # The env draws each episode's mode; the actor trains on it.
    args.env.commands["motion"].goal_modes = dict(args.runner.g1d_goal_modes)
    if args.runner.g1d_wrist_payload > 0:
      add_wrist_payload(args.env, (0.0, args.runner.g1d_wrist_payload))
      print(f"[INFO] G1-D wrist payload: up to {args.runner.g1d_wrist_payload:g} kg")
    if args.runner.g1d_hands != "dex3":
      use_hands(args.env, args.runner.g1d_hands)
      print(f"[INFO] G1-D hands: {args.runner.g1d_hands}, held by the column")
    if args.runner.g1d_body_sysid:
      use_body_sysid(args.env, randomize=args.runner.g1d_chassis_randomize)
      print(
        "[INFO] G1-D body sysid: chassis dead time + accel limits, column height, "
        f"waist gains; chassis response randomized: {args.runner.g1d_chassis_randomize}"
      )
    action = args.env.actions["joint_pos"]
    action.chassis_exact_lag = args.runner.g1d_chassis_exact_lag
    action.waist_vel_limit = args.runner.g1d_waist_vel_limit
    if args.runner.g1d_self_collision:
      use_self_collision(args.env)
    if any(args.runner.g1d_odometry_delay):
      use_odometry_delay(args.env, args.runner.g1d_odometry_delay)
    if args.runner.mimicnow.failure_resets:
      use_practice_end(args.env)
    print(
      f"[INFO] G1-D chassis exact lag: {args.runner.g1d_chassis_exact_lag}, waist "
      f"speed limit: {args.runner.g1d_waist_vel_limit:g} rad/s, self-collision: "
      f"{args.runner.g1d_self_collision}, odometry delay: "
      f"{tuple(args.runner.g1d_odometry_delay)} steps, actor goal noise: "
      f"{args.runner.g1d_goal_noise:g}, odometry noise: "
      f"{args.runner.g1d_odometry_noise}"
    )

  args.env.commands["motion"].sampling_mode = (
    "external" if args.runner.sampling_mode == "return" else args.runner.sampling_mode
  )

  set_goal_frame_stride(args.runner.goal_frame_stride)
  env = create_env(args.env, args.num_envs, device)

  # Init Runner
  runner = SuperMimicRunner(
    env=env,
    cfg=args.runner,
    task_id=chosen_task,
    registry_name=args.registry_name,
    device=device,
  )

  runner.run()
  finalize()


if __name__ == "__main__":
  main()
