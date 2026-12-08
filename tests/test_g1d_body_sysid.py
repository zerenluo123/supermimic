"""The G1-D body sysid: the action term's chassis response and column command against
BanzhiFlywheel main's ``AxisResponseSim`` / ``body_targets``, and the world model's
held-back commands."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from supermimic.g1d import constants as C
from supermimic.g1d.env_cfg import G1DAction


def _main_axis(delay, gain, accel, decel, tau, dt, cmds, start=0.0):
  """BanzhiFlywheel g1d_sysid.AxisResponseSim, its queue and state filled with
  ``start`` (main resets them to 0)."""
  queue = [start / gain] * max(0, round(delay / dt))
  r = y = start
  k = 1.0 if tau <= 0 else min(1.0, dt / tau)
  out = []
  for cmd in cmds:
    queue.append(cmd)
    u = gain * queue.pop(0)
    up = abs(u) > abs(r) and (r == 0.0 or (u > 0) == (r > 0))
    step = (accel if up else decel) * dt
    r = r + max(-step, min(step, u - r))
    y += (r - y) * k
    out.append(y)
  return out


def _term(num_envs: int, speed: torch.Tensor, column: torch.Tensor) -> G1DAction:
  """A body-sysid action term on a stub robot: two lift slides (joints 0, 1) whose
  sum is ``column``, the chassis at ``speed`` (forward, yaw rate)."""
  term = object.__new__(G1DAction)
  term._env = SimpleNamespace(device="cpu")
  dt = 0.02
  term._step_dt = dt
  term.nominal_delay = torch.tensor([round(d / dt) for d in C.SYSID_DELAY])
  term.delay = term.nominal_delay.repeat(num_envs, 1)
  term.nominal_accel = torch.tensor(C.SYSID_ACCEL)
  term.nominal_decel = torch.tensor(C.SYSID_DECEL)
  term.accel = term.nominal_accel.repeat(num_envs, 1)
  term.decel = term.nominal_decel.repeat(num_envs, 1)
  term._gain = torch.tensor(C.SYSID_GAIN)
  term._lag = min(1.0, dt / C.SYSID_TAU)
  term._cmd_history = torch.zeros(num_envs, G1DAction.CMD_HISTORY, 2)
  term._slewed = torch.zeros(num_envs, 2)
  term._filt_vel = torch.zeros(num_envs, 2)
  term._lift_target = torch.zeros(num_envs)
  term._restart = torch.ones(num_envs, dtype=torch.bool)
  term.lift_ids = torch.tensor([0, 1])
  joint_pos = (0.5 * column).unsqueeze(-1).repeat(1, 2)
  term._entity = SimpleNamespace(data=SimpleNamespace(joint_pos=joint_pos))
  term._chassis_speed = lambda: speed.clone()
  return term


@pytest.mark.parametrize("start", [0.0, 0.4])
def test_chassis_response_steps_mains_axis_response(start):
  speed = torch.tensor([[start, start / 2]])
  term = _term(1, speed, torch.tensor([0.2]))
  cmds = [1.0] * 40 + [-0.3] * 60 + [0.0] * 40
  got = []
  for c in cmds:
    term._sysid_step(torch.tensor([c]), torch.tensor([c / 2]), torch.tensor([0.2]))
    got.append(term._filt_vel[0].tolist())
  got = torch.tensor(got)
  for axis in range(2):
    want = _main_axis(
      C.SYSID_DELAY[axis],
      C.SYSID_GAIN[axis],
      C.SYSID_ACCEL[axis],
      C.SYSID_DECEL[axis],
      C.SYSID_TAU,
      0.02,
      [c * (1, 0.5)[axis] for c in cmds],
      start=speed[0, axis].item(),
    )
    torch.testing.assert_close(got[:, axis], torch.tensor(want), atol=1e-5, rtol=0)
  # The forward speed holds the start speed through the 0.14 s dead time.
  assert got[: round(0.14 / 0.02), 0].eq(start).all()


def test_chassis_response_reads_each_envs_dead_time_and_limits():
  term = _term(2, torch.zeros(2, 2), torch.zeros(2))
  term.delay[1] = torch.tensor([8, 6])
  term.accel[1] = 2 * term.nominal_accel
  for _ in range(9):
    term._sysid_step(torch.ones(2), torch.ones(2), torch.zeros(2))
  # Env 0: 9 - 7 steps at 0.35 m/s^2; env 1: 9 - 8 at 0.7.
  assert term._slewed[0, 0].item() == pytest.approx(2 * 0.35 * 0.02)
  assert term._slewed[1, 0].item() == pytest.approx(1 * 0.7 * 0.02)
  assert term._slewed[1, 1].item() == pytest.approx(3 * 2 * 1.8 * 0.02)


def test_cmd_history_holds_the_commands_the_dead_time_has_not_applied():
  term = _term(1, torch.tensor([[0.5, 0.1]]), torch.zeros(1))
  hist = term.cmd_history
  assert hist.shape == (1, G1DAction.CMD_HISTORY, 2)
  torch.testing.assert_close(hist[0], torch.tensor([0.5, 0.1 / 0.97]).expand(8, 2))
  for k in range(3):
    term._sysid_step(torch.tensor([float(k)]), torch.tensor([0.0]), torch.zeros(1))
  assert term.cmd_history[0, -3:, 0].tolist() == [0.0, 1.0, 2.0]


def test_column_height_command_follows_mains_rate_and_lead():
  term = _term(1, torch.zeros(1, 2), torch.tensor([0.1]))
  zero = torch.zeros(1)
  heights = []
  for _ in range(20):  # the measured column stays at 0.1
    term._sysid_step(zero, zero, torch.tensor([0.42]))
    heights.append(term._lift_target.item())
  step = C.SYSID_LIFT_SPEED * 0.02
  assert heights[0] == pytest.approx(0.1 + step)
  assert max(heights) == pytest.approx(0.1 + C.SYSID_LIFT_LEAD)
  # At the command the target stays put, the lead clamp off (main's condition).
  term = _term(1, torch.zeros(1, 2), torch.tensor([0.3]))
  term._sysid_step(zero, zero, torch.tensor([0.3]))
  term._entity.data.joint_pos[:] = 0.1
  term._sysid_step(zero, zero, torch.tensor([0.3]))
  assert term._lift_target.item() == pytest.approx(0.3)
  # Beyond the range the command is clipped.
  term._sysid_step(zero, zero, torch.tensor([0.9]))
  assert term._lift_target.item() <= C.COLUMN_LIMIT[1]


def test_randomized_response_stays_in_its_ranges():
  torch.manual_seed(0)
  term = _term(4000, torch.zeros(4000, 2), torch.zeros(4000))
  term.randomize_response(torch.arange(1, 4000), 1, (0.8, 1.2))
  assert term.delay[0].tolist() == term.nominal_delay.tolist()
  shift = term.delay[1:] - term.nominal_delay
  assert set(shift.unique().tolist()) == {-1, 0, 1}
  for limit, nominal in ((term.accel, C.SYSID_ACCEL), (term.decel, C.SYSID_DECEL)):
    factor = limit[1:] / torch.tensor(nominal)
    assert factor.min() >= 0.8 and factor.max() <= 1.2


def test_dynamics_reads_and_shifts_the_held_back_commands():
  from supermimic.models import Dynamics

  rep = SimpleNamespace(
    rep_state_dim=5,
    dt=0.02,
    prediction_dim=5,
    apply_prediction=lambda aux, rep_state, pred, dt: (aux, rep_state + pred),
  )
  dyn = Dynamics(
    rep,
    num_actions=4,
    sim_ctx_dim=1,
    action_scale=torch.tensor([1.0, 1.0, 1.5, 0.6]),
    action_offset=torch.zeros(4),
    hidden_dims=(16,),
    tanh_mask=torch.tensor([False, False, True, True]),
    bf16=False,
    cmd_dims=(2, 3),
    cmd_history=3,
  )
  assert dyn.mlp[0].in_features == 5 + 4 + 1 + 3 * 2
  hist = torch.zeros(2, 3, 2)
  action = torch.tensor([[0.0, 0.0, 10.0, 0.0], [0.0, 0.0, 0.0, -10.0]])
  new = dyn.push_cmd_history(hist, action)
  torch.testing.assert_close(new[:, :2], hist[:, 1:])
  torch.testing.assert_close(new[:, -1], torch.tensor([[1.5, 0.0], [0.0, -0.6]]))
  args = (torch.zeros(2, 5), action, torch.zeros(2, 7), torch.zeros(2, 1))
  _, a = dyn(*args, hist)
  _, b = dyn(*args, new)
  assert not torch.allclose(a, b)  # the held-back commands reach the model
  plain = Dynamics(
    rep, 4, 1, torch.ones(4), torch.zeros(4), hidden_dims=(16,), bf16=False
  )
  assert plain.mlp[0].in_features == 5 + 4 + 1
  assert plain.push_cmd_history(None, action) is None
