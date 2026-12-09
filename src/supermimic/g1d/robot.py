"""mjlab entity for the G1-D, the plant of SuperMimic-Reproduced (g1d).

* Upper body: MuJoCo position actuators with the G1 motor model (kp = armature *
  (10 Hz)^2, damping ratio 2, BeyondMimic action scale 0.25 * effort / kp); the
  waist pitch takes the Unitree self-locking gains.
* Chassis: velocity drives on the planar x / y / yaw joints with a first-order time
  constant TAU (kv = mass / TAU on x and y, inertia / TAU on yaw). The command is
  (vx, wz) in the heading frame.
* Column: velocity drives on both slides (kv = 0.5 * m_stage / TAU each) plus a
  gravity feed-forward, the weight each slide carries; the MJCF equality keeps the
  two slides equal. With ``body_sysid`` (the real robot's, ``constants.SYSID_*``)
  stiff position drives with that feed-forward instead, and the waist takes the
  Unitree gains, efforts and armature. ``lift_carries_its_load`` re-reads that weight from each env's
  masses, so a load the env adds (a wrist payload) is held like the real
  lead-screw column holds it, instead of sinking the column.
* No self-collision (``NO_SELF_COLLISION``); robot geoms still collide with the
  ground plane. ``SELF_COLLISION`` (``use_self_collision``) lets them touch each
  other, as SuperMimic's G1 does, apart from ``SELF_COLLISION_EXCLUDES``.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass, field

import mujoco
import numpy as np
import torch
from mjlab.actuator import (
  BuiltinPositionActuator,
  BuiltinPositionActuatorCfg,
  BuiltinVelocityActuator,
  BuiltinVelocityActuatorCfg,
)
from mjlab.actuator import builtin_group as _builtin_group
from mjlab.actuator.actuator import TransmissionType
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1c
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.utils.spec_config import CollisionCfg

from supermimic.g1d import constants as C

COLLISION_GEOMS = r".*_col_[0-9]+"
GRAVITY = 9.81  # the column feed-forward's g

# The simulation platform's G1-D with Sharpa Wave hands (asset library
# Assets/Robots/g1d_sharpa_wave/robot.urdf, release 106) is our G1-D with another
# hand on the same flange, the palm link's origin. Each hand (35 links, fingers at
# the mechanical zero) lumped into one rigid body in the palm link's frame.
SHARPA_WAVE_HANDS = {
  "left": dict(
    mass=1.311765,
    ipos=(0.095893, -0.000796, 0.008722),
    iquat=(0.657026, 0.750725, 0.042119, -0.054361),
    inertia=(1.430599e-03, 3.763606e-03, 4.675559e-03),
  ),
  "right": dict(
    mass=1.309765,
    ipos=(0.089436, 0.000781, 0.008480),
    iquat=(-0.663690, 0.747955, 0.008601, -0.002364),
    inertia=(1.453267e-03, 3.320994e-03, 4.252102e-03),
  ),
}
# The final G1-D with Wuji Hand 2.1 hands in gloves (Assets/Robots/
# g1d_wuji_hand2_1_with_glove/robot.urdf, release 121), the same G1-D otherwise. Each
# hand and its bridge flange (44 links, mounted 13 mm past the palm link's origin)
# lumped as the Sharpa Wave ones.
WUJI_GLOVE_HANDS = {
  "left": dict(
    mass=0.733800,
    ipos=(0.101833, 0.001431, 0.006539),
    iquat=(0.750535, -0.657991, 0.013274, 0.059738),
    inertia=(8.150120e-04, 2.031463e-03, 2.727679e-03),
  ),
  "right": dict(
    mass=0.733800,
    ipos=(0.101834, -0.001431, 0.006539),
    iquat=(0.750533, 0.657993, 0.013277, -0.059741),
    inertia=(8.150058e-04, 2.031412e-03, 2.727619e-03),
  ),
}
RIGID_HANDS = {"sharpa_wave": SHARPA_WAVE_HANDS, "wuji_glove": WUJI_GLOVE_HANDS}
# The platform's G1-D with these hands as one model (``build_wuji_glove_xml``): the
# hands collide (a palm-and-fingers box and a thumb box each) and the joint ranges are
# the platform's, the shoulders and elbows wider than g1d.xml's.
PLATFORM_WUJI_GLOVE = "platform_wuji_glove"
HANDS = ("dex3", *RIGID_HANDS, PLATFORM_WUJI_GLOVE)


def _use_rigid_hands(spec: mujoco.MjSpec, hands: dict[str, dict]) -> None:
  """Replace each Dex3 hand (palm and fingers) with one rigid body of ``hands``."""
  for side, inertial in hands.items():
    palm = spec.body(f"{side}_hand_palm_link")
    for finger in list(palm.bodies):
      spec.delete(finger)
    palm.explicitinertial = True
    for k, v in inertial.items():
      setattr(palm, k, v)


def load_spec(visual_mesh_dir: str | None = None, hands: str = "dex3") -> mujoco.MjSpec:
  """G1-D spec for simulation: visual geoms (and the meshes only they use), the
  XML floor and light are dropped, so only the small collider meshes ship.

  ``visual_mesh_dir`` (a directory with the XML's visual STL meshes, which do not
  ship) keeps the visual geoms, for viewing; they collide with nothing.
  ``hands``: ``dex3`` (the XML's), ``sharpa_wave`` (``SHARPA_WAVE_HANDS``) or
  ``wuji_glove`` (``WUJI_GLOVE_HANDS``), which keep the Dex3 palm geoms, or
  ``platform_wuji_glove`` (``g1d_wuji_glove.xml``, ``PLATFORM_WUJI_GLOVE``)."""
  if hands not in HANDS:
    raise ValueError(f"hands {hands!r}: one of {HANDS}")
  xml = C.G1D_WUJI_GLOVE_XML if hands == PLATFORM_WUJI_GLOVE else C.G1D_XML
  spec = mujoco.MjSpec.from_file(str(xml))
  if hands in RIGID_HANDS:
    _use_rigid_hands(spec, RIGID_HANDS[hands])
  for g in list(spec.geoms):
    if (g.classname.name == "visual" and visual_mesh_dir is None) or g.name == "floor":
      spec.delete(g)
  used = {g.meshname for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH}
  for m in list(spec.meshes):
    if m.name not in used:
      spec.delete(m)
    elif visual_mesh_dir is not None and m.file.lower().endswith(".stl"):
      m.file = os.path.join(os.path.abspath(visual_mesh_dir), os.path.basename(m.file))
  for light in list(spec.lights):
    spec.delete(light)
  # Without self-collision (contype 0) these pairs never touch anyway.
  for body1, body2 in SELF_COLLISION_EXCLUDES:
    spec.add_exclude(bodyname1=body1, bodyname2=body2)
  # The XML's <size memory> conflicts with the scene when mjlab attaches the entity.
  spec.memory = -1
  return spec


@functools.lru_cache(maxsize=1)
def load_model() -> mujoco.MjModel:
  return load_spec().compile()


def _subtree_ids(model: mujoco.MjModel, root: int) -> list[int]:
  ids = [root]
  for b in range(root + 1, model.nbody):  # bodies are topologically ordered
    if int(model.body_parentid[b]) in ids:
      ids.append(b)
  return ids


def _subtree_mass(model: mujoco.MjModel, body: str) -> float:
  return float(model.body_mass[_subtree_ids(model, model.body(body).id)].sum())


@functools.lru_cache(maxsize=1)
def drive_params() -> dict[str, float]:
  """Velocity-drive gains and the column feed-forward, at the zero pose."""
  m = load_model()
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  M = np.zeros((m.nv, m.nv))
  mujoco.mj_fullM(m, d, M)
  yaw_dof = int(m.jnt_dofadr[m.joint(C.BASE_JOINTS[2]).id])
  mass = float(m.body_mass.sum())
  m_mt, m_it = _subtree_mass(m, "LZ_mt_Link"), _subtree_mass(m, "LZ_it_Link")
  # Effective mass of one slide coordinate when both slides carry half the column.
  m_stage = (m_mt - m_it) + 4.0 * m_it
  g = GRAVITY
  return {
    "kv_xy": mass / C.TAU,
    "kv_yaw": float(M[yaw_dof, yaw_dof]) / C.TAU,
    "kv_lift": 0.5 * m_stage / C.TAU,
    "ff_mt": m_mt * g,
    "ff_it": m_it * g,
  }


def stiff_drive_params() -> dict[str, float]:
  """Chassis velocity-loop gains of the stiff chassis: the drive_params masses and
  inertia over STIFF_LOOP_TAU instead of TAU."""
  p = drive_params()
  scale = C.TAU / C.STIFF_LOOP_TAU
  return {"kv_xy": p["kv_xy"] * scale, "kv_yaw": p["kv_yaw"] * scale}


def _motor(kind: str) -> tuple[float, float, float, float]:
  """(stiffness, damping, effort, armature) of an upper-body motor class."""
  if kind == "5020":
    return (
      g1c.STIFFNESS_5020,
      g1c.DAMPING_5020,
      g1c.ACTUATOR_5020.effort_limit,
      g1c.ARMATURE_5020,
    )
  if kind == "4010":
    return (
      g1c.STIFFNESS_4010,
      g1c.DAMPING_4010,
      g1c.ACTUATOR_4010.effort_limit,
      g1c.ARMATURE_4010,
    )
  if kind == "waist_yaw":
    return (
      g1c.STIFFNESS_7520_14,
      g1c.DAMPING_7520_14,
      g1c.ACTUATOR_7520_14.effort_limit,
      g1c.ARMATURE_7520_14,
    )
  if kind == "waist_pitch":
    return (
      C.WAIST_PITCH_KP,
      C.WAIST_PITCH_KD,
      C.WAIST_PITCH_EFFORT,
      2.0 * g1c.ARMATURE_5020,
    )
  raise KeyError(kind)


def upper_action_scale() -> list[float]:
  """16 position scales: 0.25 * effort / kp (G1 rule), the waist pitch by hand."""
  out = []
  for kind in C.UPPER_MOTORS:
    if kind == "waist_pitch":
      out.append(C.WAIST_PITCH_SCALE)
      continue
    kp, _, effort, _ = _motor(kind)
    out.append(0.25 * effort / kp)
  return out


def default_state_q() -> list[float]:
  """Nominal state joints ``[column, 16 upper]``."""
  return [0.0] + [C.DEFAULT_JOINT_POS.get(n, 0.0) for n in C.UPPER_JOINTS]


class _VelocityFeedForwardActuator(BuiltinVelocityActuator):
  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    super().edit_spec(spec, target_names)
    for act, name in zip(self._mjs_actuators, target_names, strict=True):
      act.biasprm[0] = self.cfg.feed_forward[name]


class _PositionFeedForwardActuator(BuiltinPositionActuator):
  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    super().edit_spec(spec, target_names)
    for act, name in zip(self._mjs_actuators, target_names, strict=True):
      act.biasprm[0] = self.cfg.feed_forward[name]


# mjlab routes builtin actuators to their target tensor by exact type: ctrl of these
# is the velocity / position target.
_builtin_group._TARGET_TENSOR_MAP[
  (_VelocityFeedForwardActuator, TransmissionType.JOINT)
] = "joint_vel_target"
_builtin_group._TARGET_TENSOR_MAP[
  (_PositionFeedForwardActuator, TransmissionType.JOINT)
] = "joint_pos_target"
_FEED_FORWARD_ACTUATORS = (_VelocityFeedForwardActuator, _PositionFeedForwardActuator)


@dataclass(kw_only=True)
class VelocityFeedForwardActuatorCfg(BuiltinVelocityActuatorCfg):
  """<velocity> drive plus a constant force: f = kv (ctrl - qdot) + ff (MuJoCo's
  bias term, so implicitfast still integrates the damping implicitly). Used for
  the lift slides with their gravity load as ff."""

  feed_forward: dict[str, float] = field(default_factory=dict)

  def build(self, entity, target_ids, target_names):
    return _VelocityFeedForwardActuator(self, entity, target_ids, target_names)


@dataclass(kw_only=True)
class PositionFeedForwardActuatorCfg(BuiltinPositionActuatorCfg):
  """<position> drive plus a constant force, the body sysid's lift slides."""

  feed_forward: dict[str, float] = field(default_factory=dict)

  def build(self, entity, target_ids, target_names):
    return _PositionFeedForwardActuator(self, entity, target_ids, target_names)


@requires_model_fields("actuator_biasprm")
def lift_carries_its_load(env, env_ids: torch.Tensor | None) -> None:
  """Startup event, after any mass event: each lift slide's gravity feed-forward
  becomes the weight of its env's subtree (``drive_params``'s ``ff_mt`` / ``ff_it``
  with the env's masses), so the column tracks its velocity command whatever it
  carries."""
  robot = env.scene["robot"]
  (lift,) = [a for a in robot.actuators if isinstance(a, _FEED_FORWARD_ACTUATORS)]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  model = env.sim.mj_model
  joints = robot.indexing.joint_ids[lift.target_ids].tolist()
  for joint, ctrl in zip(joints, lift.global_ctrl_ids.tolist(), strict=True):
    bodies = _subtree_ids(model, int(model.jnt_bodyid[joint]))
    mass = env.sim.model.body_mass[env_ids][:, bodies].sum(-1)
    env.sim.model.actuator_biasprm[env_ids, ctrl, 0] = mass * GRAVITY


def _actuators(body_sysid: bool = False) -> tuple:
  sysid_waist = {"waist_pitch": C.SYSID_WAIST_PITCH, "waist_yaw": C.SYSID_WAIST_YAW}
  acts = []
  for name, kind in zip(C.UPPER_JOINTS, C.UPPER_MOTORS, strict=True):
    kp, kd, effort, arm = _motor(kind)
    if body_sysid and kind in sysid_waist:
      (kp, kd, effort), arm = sysid_waist[kind], C.SYSID_WAIST_ARMATURE
    acts.append(
      BuiltinPositionActuatorCfg(
        target_names_expr=(name,),
        stiffness=kp,
        damping=kd,
        effort_limit=effort,
        armature=arm,
      )
    )
  p = drive_params()
  acts.append(
    BuiltinVelocityActuatorCfg(
      target_names_expr=C.BASE_JOINTS[:2], damping=p["kv_xy"], effort_limit=1.0e5
    )
  )
  acts.append(
    BuiltinVelocityActuatorCfg(
      target_names_expr=C.BASE_JOINTS[2:], damping=p["kv_yaw"], effort_limit=1.0e5
    )
  )
  feed_forward = {C.LIFT_JOINTS[0]: p["ff_mt"], C.LIFT_JOINTS[1]: p["ff_it"]}
  if body_sysid:
    acts.append(
      PositionFeedForwardActuatorCfg(
        target_names_expr=C.LIFT_JOINTS,
        stiffness=C.SYSID_LIFT_KP,
        damping=C.SYSID_LIFT_KD,
        effort_limit=C.SYSID_LIFT_EFFORT,
        feed_forward=feed_forward,
      )
    )
  else:
    acts.append(
      VelocityFeedForwardActuatorCfg(
        target_names_expr=C.LIFT_JOINTS,
        damping=p["kv_lift"],
        effort_limit=1.0e5,
        feed_forward=feed_forward,
      )
    )
  return tuple(acts)


NO_SELF_COLLISION = CollisionCfg(
  geom_names_expr=(COLLISION_GEOMS,),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=0,
)

# mjlab's G1 ``FULL_COLLISION``, which SuperMimic trains with (it drops only the
# self-collision penalty): every collision geom touches every other, frictionless
# (condim 1; against the ground the plane's condim 3 wins), MuJoCo skipping each
# body's parent.
SELF_COLLISION = CollisionCfg(
  geom_names_expr=(COLLISION_GEOMS,),
  contype=1,
  conaffinity=1,
  condim=1,
  priority=0,
)
# Body pairs whose collision spheres overlap in ordinary poses though the real parts
# never meet (``load_spec`` excludes them): the outer column and the waist pitch
# housing on the inner one (84 mm deep at the default pose), and each upper arm and
# its own forearm at the elbow (35 mm). No other pair touches at the default pose.
SELF_COLLISION_EXCLUDES = (
  ("LZ_ot_Link", "Pitching_Link"),
  ("left_shoulder_yaw_link", "left_wrist_pitch_link"),
  ("right_shoulder_yaw_link", "right_wrist_pitch_link"),
)


def get_g1d_robot_cfg(
  visual_mesh_dir: str | None = None, hands: str = "dex3", body_sysid: bool = False
) -> EntityCfg:
  """``visual_mesh_dir``, ``hands``: see :func:`load_spec`. The drive gains and
  column feed-forward are those of the Dex3 G1-D (``drive_params``); with other
  hands, add ``lift_carries_its_load`` so the column holds their weight.
  ``body_sysid``: the real robot's waist and column drives (``_actuators``)."""
  return EntityCfg(
    # mjlab wraps a fixed-base entity in a mocap body at init_state.pos; AGV_link
    # keeps its XML offset (0.1113 m) below it. Unmatched joints default to 0.
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, 0.0),
      joint_pos=dict(C.DEFAULT_JOINT_POS),
      joint_vel={".*": 0.0},
    ),
    collisions=(NO_SELF_COLLISION,),
    spec_fn=functools.partial(load_spec, visual_mesh_dir, hands),
    articulation=EntityArticulationInfoCfg(
      actuators=_actuators(body_sysid), soft_joint_pos_limit_factor=0.9
    ),
  )
