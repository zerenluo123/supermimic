"""Tests for rebuilding a runner config from a wandb-serialized dict."""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearnerCfg,
)
from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg


def _serialized(cfg: SuperMimicRunnerCfg) -> dict:
  """What wandb hands back: the cfg after a JSON round-trip."""
  return json.loads(json.dumps(asdict(cfg)))


@pytest.mark.parametrize(
  "policy_cls", [ActorCriticPolicyLearnerCfg, BpttPolicyLearnerCfg]
)
def test_roundtrip_identity(policy_cls):
  # Non-default sizes: a rebuild that ignored the config would still match on
  # defaults; the tuple field doubles as the list-vs-tuple coercion check.
  cfg = SuperMimicRunnerCfg(
    dynamics_hidden_dims=(128, 128), latent_dim=64, policy=policy_cls()
  )
  rebuilt = load_runner_cfg({"runner_cfg": _serialized(cfg)})
  assert type(rebuilt.policy) is policy_cls
  assert rebuilt == cfg


def test_unknown_keys_ignored():
  raw = _serialized(SuperMimicRunnerCfg())
  raw["removed_field"] = 3
  raw["tasks"]["velocity"]["also_removed"] = 1
  assert load_runner_cfg({"runner_cfg": raw}) == SuperMimicRunnerCfg()


def test_missing_fields_warn_with_dotted_paths(capsys):
  raw = _serialized(SuperMimicRunnerCfg())
  del raw["dynamics_hidden_dims"]
  del raw["tasks"]["velocity"]["window_frames"]
  load_runner_cfg({"runner_cfg": raw})
  out = capsys.readouterr().out
  assert "dynamics_hidden_dims" in out
  assert "tasks.velocity.window_frames" in out


def test_missing_changed_default_takes_the_value_trained_with(capsys):
  """G1-D runs saved before the body point could move trained it at the chest;
  the other representations have no body point and take today's default."""
  assert SuperMimicRunnerCfg().g1d_urr_body_point == "waist"
  raw = _serialized(SuperMimicRunnerCfg(representation="g1d"))
  del raw["g1d_urr_body_point"]
  assert load_runner_cfg({"runner_cfg": raw}).g1d_urr_body_point == "chest"
  assert "'g1d_urr_body_point': 'chest'" in capsys.readouterr().out
  # Saved, it is kept.
  raw = _serialized(SuperMimicRunnerCfg(representation="g1d"))
  assert load_runner_cfg({"runner_cfg": raw}).g1d_urr_body_point == "waist"
  raw = _serialized(SuperMimicRunnerCfg())
  del raw["g1d_urr_body_point"]
  assert load_runner_cfg({"runner_cfg": raw}) == SuperMimicRunnerCfg()


def test_runs_saved_before_the_platform_robot_load_dex3_with_column_velocity():
  """G1-D runs saved before the hands and the column-velocity switch existed (26325)
  trained on Dex3 hands with an actor that reads the column velocity."""
  raw = _serialized(SuperMimicRunnerCfg(representation="g1d"))
  del raw["g1d_hands"], raw["g1d_actor_column_vel"]
  cfg = load_runner_cfg({"runner_cfg": raw})
  assert (cfg.g1d_hands, cfg.g1d_actor_column_vel) == ("dex3", True)
  # Saved, they are kept.
  raw = _serialized(
    SuperMimicRunnerCfg(
      representation="g1d", g1d_hands="sharpa_wave", g1d_actor_column_vel=False
    )
  )
  cfg = load_runner_cfg({"runner_cfg": raw})
  assert (cfg.g1d_hands, cfg.g1d_actor_column_vel) == ("sharpa_wave", False)


_ALIGNMENT = {
  "g1d_body_sysid": True,
  "g1d_chassis_exact_lag": True,
  "g1d_waist_vel_limit": 5.0,
  "g1d_self_collision": True,
  "g1d_odometry_delay": (4, 6),
  "g1d_goal_noise": 0.05,
}


def test_runs_saved_before_the_platform_alignment_load_without_it():
  """G1-D runs saved before the body sysid and the platform's alignment switches
  existed (32053) trained without them."""
  raw = _serialized(SuperMimicRunnerCfg(representation="g1d"))
  for name in _ALIGNMENT:
    del raw[name]
  cfg = load_runner_cfg({"runner_cfg": raw})
  assert {name: getattr(cfg, name) for name in _ALIGNMENT} == {
    "g1d_body_sysid": False,
    "g1d_chassis_exact_lag": False,
    "g1d_waist_vel_limit": 0.0,
    "g1d_self_collision": False,
    "g1d_odometry_delay": (0, 0),
    "g1d_goal_noise": 0.0,
  }
  # Saved, they are kept (38889).
  raw = _serialized(SuperMimicRunnerCfg(representation="g1d", **_ALIGNMENT))
  cfg = load_runner_cfg({"runner_cfg": raw})
  assert {name: getattr(cfg, name) for name in _ALIGNMENT} == _ALIGNMENT


def test_missing_runner_cfg_raises():
  with pytest.raises(ValueError, match="runner_cfg"):
    load_runner_cfg({})
  with pytest.raises(ValueError, match="runner_cfg"):
    load_runner_cfg({"runner_cfg": {}})


def test_representation_must_match_task_id():
  check_representation_matches("SuperMimic-GenCoord-G1", "gencoord")
  check_representation_matches("SuperMimic-MaxCoord-G1", "maxcoord")
  with pytest.raises(ValueError, match="maxcoord"):
    check_representation_matches("SuperMimic-MaxCoord-G1", "gencoord")
  with pytest.raises(ValueError, match="gencoord"):
    check_representation_matches("SuperMimic-GenCoord-G1", "maxcoord")
