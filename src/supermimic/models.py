from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from rsl_rl.modules import EmpiricalNormalization
from tensordict import TensorDict

if TYPE_CHECKING:
  from supermimic.representations import StateRepresentation
  from supermimic.tasks.task_spec import TaskSpec


class _CudaGraphNormalization(EmpiricalNormalization):
  """EmpiricalNormalization with in-place _std update for CUDA graph compatibility.

  The upstream update() does ``self._std = torch.sqrt(self._var)`` which creates
  a new tensor, invalidating data pointers captured by CUDA graphs (the
  captured training updates). This subclass uses copy_() instead.
  """

  @torch.jit.unused
  def update(self, x: torch.Tensor) -> None:
    std_buf = self._std
    super().update(x)
    std_buf.copy_(self._std)
    self._std = std_buf


def build_mlp(
  input_dim: int,
  hidden_dims: tuple[int, ...],
  output_dim: int,
) -> nn.Sequential:
  """Build an MLP: ``input_dim → (Linear → LN → GELU)* → Linear(output_dim)``."""
  layers: list[nn.Module] = []
  curr = input_dim
  for h in hidden_dims:
    layers += [nn.Linear(curr, h), nn.LayerNorm(h), nn.GELU()]
    curr = h
  layers.append(nn.Linear(curr, output_dim))
  return nn.Sequential(*layers)


class Dynamics(nn.Module):
  """Differentiable forward model: ``(rep_state, action, aux_state) -> (next_aux, next_rep)``.

  ``action`` is the raw post-clamp policy output — same distribution the
  policy sees back as ``last_action`` in its observation. Dynamics applies
  ``proc = action * scale + offset`` internally before normalization, with
  ``tanh(action)`` on the entries of ``tanh_mask`` when one is given (the
  G1-D's speed commands).

  ``cmd_dims`` / ``cmd_history``: a plant with a dead time on some commands (the
  G1-D body sysid's chassis) acts on commands sent before this step, which the state
  does not show. The model then also reads the last ``cmd_history`` proc values of
  the ``cmd_dims`` entries (``forward``'s ``cmd_history``, oldest first, normalized
  with those entries' action statistics); the caller keeps them with
  ``push_cmd_history``, PartyMimic's previous action to its world model.
  """

  def __init__(
    self,
    representation: StateRepresentation,
    num_actions: int,
    sim_ctx_dim: int,
    action_scale: torch.Tensor,
    action_offset: torch.Tensor,
    hidden_dims: tuple[int, ...],
    tanh_mask: torch.Tensor | None = None,
    bf16: bool = True,
    cmd_dims: tuple[int, ...] = (),
    cmd_history: int = 0,
  ):
    super().__init__()

    self.bf16 = bf16  # the MLP under bfloat16 autocast on CUDA (upstream d88804a)
    self.num_rep_state = representation.rep_state_dim
    self.num_actions = num_actions
    self.dt = representation.dt
    self._apply_prediction = representation.apply_prediction

    self.register_buffer("action_scale", action_scale.clone())
    self.register_buffer("action_offset", action_offset.clone())
    # A None buffer stays out of the state dict.
    self.tanh_mask: torch.Tensor | None
    self.register_buffer("tanh_mask", None if tanh_mask is None else tanh_mask.clone())

    self.state_normalizer = _CudaGraphNormalization(self.num_rep_state)
    self.action_normalizer = _CudaGraphNormalization(num_actions)
    self.cmd_history = cmd_history if cmd_dims else 0
    self.register_buffer(
      "cmd_dims", torch.tensor(cmd_dims, dtype=torch.long), persistent=False
    )

    self.mlp = build_mlp(
      self.num_rep_state + num_actions + sim_ctx_dim + self.cmd_history * len(cmd_dims),
      hidden_dims,
      output_dim=representation.prediction_dim,
    )

  def proc(self, action: torch.Tensor) -> torch.Tensor:
    """Map raw policy output to proc joint commands: ``action * scale + offset``."""
    if self.tanh_mask is not None:
      action = torch.where(self.tanh_mask, torch.tanh(action), action)
    return action * self.action_scale + self.action_offset

  def push_cmd_history(
    self, cmd_history: torch.Tensor | None, action: torch.Tensor
  ) -> torch.Tensor | None:
    """``cmd_history`` ``(..., cmd_history, len(cmd_dims))`` after ``action``."""
    if not self.cmd_history:
      return None
    new = self.proc(action)[..., self.cmd_dims].unsqueeze(-2)
    return torch.cat([cmd_history[..., 1:, :], new], dim=-2)

  def forward(
    self,
    rep_state: torch.Tensor,
    action: torch.Tensor,
    aux_state: torch.Tensor,
    sim_ctx: torch.Tensor,
    cmd_history: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    state_norm = self.state_normalizer(rep_state)
    action_norm = self.action_normalizer(self.proc(action))
    parts = [state_norm, action_norm, sim_ctx]
    if self.cmd_history:
      norm = self.action_normalizer
      mean = norm._mean[0, self.cmd_dims]
      std = norm._std[0, self.cmd_dims] + norm.eps
      parts.append(((cmd_history - mean) / std).flatten(-2))
    x = torch.cat(parts, dim=-1)
    with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda and self.bf16):
      prediction = self.mlp(x).float()
    return self._apply_prediction(aux_state, rep_state, prediction, self.dt)

  def normalizers(self) -> list[_CudaGraphNormalization]:
    return [self.state_normalizer, self.action_normalizer]


class MultiEncoderAE(nn.Module):
  """Per-task goal encoders + shared decoder, tanh-bounded latent.

  Slots are contiguous blocks of the batch routed to each task's encoder.
  ``slot_mix`` is resolved into ``(lo, hi)`` per forward from the current
  batch size, so one instance serves both sim collection and BPTT rollout.

  Aux loss: latent BC pulling each non-anchor encoder's latent toward the
  anchor encoder's latent on the same state (anchor query stop-grad).

  Obs TensorDict layout:
    ``obs_td["history"]``            — last ``history_length`` obs frames
                                       (sensor or rep_state), (B, H, obs_dim),
                                       newest last; flattened into the
                                       decoder input
    ``obs_td[f"goal_{task.name}"]``  — full-batch goal per task; only the
                                       task's slot range is read
    ``obs_td[f"mode_{task.name}"]``  — for a task whose goal comes in parts
                                       (``TaskSpec.goal_parts``), each row's
                                       mode: 1 per part given, 0 per part
                                       withheld; without it every part is given

  A goal in parts is ScaleBFM's masked goal: the encoder reads the normalized goal
  with each withheld part zeroed, then the mode's bits.

  ``withheld_obs_dims``: obs dims the decoder never reads (zeroed after the
  normalizer in every history frame), a sensor the deployed robot lacks or whose
  reading is not trusted.
  """

  def __init__(
    self,
    obs_dim: int,
    action_dim: int,
    task_specs: list[TaskSpec],
    slot_mix: dict[str, float],
    latent_dim: int,
    hidden_dims: tuple[int, ...],
    latent_bc_weight: float,
    history_length: int,
    withheld_obs_dims: tuple[int, ...] = (),
  ):
    super().__init__()
    if not task_specs:
      raise ValueError("task_specs must be non-empty")
    self.obs_dim = obs_dim
    self.history_length = history_length
    self.latent_dim = latent_dim
    self.latent_bc_weight = latent_bc_weight
    self.task_specs = task_specs
    self._task_names = [ts.name for ts in task_specs]
    # Anchor: the first task. The aux-loss hook regularizes each non-anchor
    # encoder against the anchor encoder on the same state.
    self._anchor = self._task_names[0]
    self._aux_loss = torch.zeros(0)

    self.obs_normalizer = _CudaGraphNormalization(obs_dim)
    keep = torch.ones(obs_dim)
    keep[list(withheld_obs_dims)] = 0.0
    self.register_buffer("_obs_keep", keep, persistent=False)
    self.goal_normalizers = nn.ModuleDict(
      {ts.name: _CudaGraphNormalization(ts.goal_dim) for ts in task_specs}
    )
    # Tasks whose goal comes in parts: the number of parts, the part of each dim.
    self._num_goal_parts: dict[str, int] = {}
    for ts in task_specs:
      if ts.goal_parts is not None:
        self._num_goal_parts[ts.name] = int(ts.goal_parts.max()) + 1
        self.register_buffer(
          f"_goal_parts_{ts.name}", ts.goal_parts.long(), persistent=False
        )
    self.encoders = nn.ModuleDict(
      {
        ts.name: build_mlp(
          ts.goal_dim + self._num_goal_parts.get(ts.name, 0),
          hidden_dims,
          output_dim=latent_dim,
        )
        for ts in task_specs
      }
    )
    self.decoder = build_mlp(
      latent_dim + history_length * obs_dim,
      hidden_dims,
      output_dim=action_dim,
    )

    self.set_slot_mix(slot_mix)

  def set_slot_mix(self, slot_mix: dict[str, float]) -> None:
    """Set fractional slot allocation per task. Missing entries default to 0."""
    unknown = set(slot_mix) - set(self._task_names)
    if unknown:
      raise ValueError(f"slot_mix has unknown tasks {sorted(unknown)}")
    fractions = [slot_mix.get(name, 0.0) for name in self._task_names]
    if any(frac < 0.0 for frac in fractions):
      raise ValueError(f"slot_mix fractions must be non-negative; got {slot_mix}")
    total = sum(fractions)
    if abs(total - 1.0) > 1e-6:
      raise ValueError(f"slot_mix must sum to 1.0; got {total}")
    self._slot_fractions = fractions

  def slot_ranges(self, batch_size: int) -> list[tuple[int, int]]:
    """Contiguous ``(lo, hi)`` per task at the given batch size; last absorbs remainder."""
    ranges: list[tuple[int, int]] = []
    off = 0
    last = len(self._slot_fractions) - 1
    for i, frac in enumerate(self._slot_fractions):
      hi = batch_size if i == last else off + int(round(batch_size * frac))
      ranges.append((off, hi))
      off = hi
    return ranges

  def _encoder_input(
    self, obs_td: TensorDict, name: str, lo: int, hi: int
  ) -> torch.Tensor:
    """Task ``name``'s encoder input for rows ``[lo, hi)``: its normalized goal, or
    for a goal in parts that goal times each dim's part bit of the mode (zero for
    a withheld part, as ScaleBFM's network reads it), then the bits."""
    goal_n = self.goal_normalizers[name](obs_td[f"goal_{name}"][lo:hi])
    num_parts = self._num_goal_parts.get(name)
    if num_parts is None:
      return goal_n
    mode = obs_td.get(f"mode_{name}", None)
    if mode is None:
      mode = goal_n.new_ones(hi - lo, num_parts)
    else:
      mode = mode[lo:hi].to(goal_n.dtype)
    parts = getattr(self, f"_goal_parts_{name}")
    return torch.cat([goal_n * mode[:, parts], mode], dim=-1)

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    slots = self.slot_ranges(obs_td.shape[0])
    enc_outs: list[torch.Tensor] = []
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if lo == hi:
        continue
      enc_outs.append(self.encoders[name](self._encoder_input(obs_td, name, lo, hi)))

    self._aux_loss = self._compute_aux_loss(obs_td, slots)

    z = torch.cat([torch.tanh(eo) for eo in enc_outs], dim=0)
    history_n = self.obs_normalizer(obs_td["history"]) * self._obs_keep
    return self.decoder(torch.cat([z, history_n.flatten(start_dim=1)], dim=-1))

  def _compute_aux_loss(
    self, obs_td: TensorDict, slots: list[tuple[int, int]]
  ) -> torch.Tensor:
    """Per-env BC loss pulling each non-anchor encoder's latent toward the
    anchor encoder's latent on the same state.

    Goals are detached before the BC encoder forwards so BC's gradient only
    updates the non-anchor encoder's parameters — never the decoder or the
    anchor encoder.

    Anchor query is also under ``no_grad``. Skipped in eval mode.
    Returns ``(num_envs,)``; anchor / empty slots contribute zero.
    """
    out = torch.zeros(obs_td.shape[0], device=obs_td.device)
    if not self.training or self.latent_bc_weight == 0.0:
      return out
    anchor = self._anchor
    anchor_goal_d = self._encoder_input(obs_td, anchor, 0, obs_td.shape[0]).detach()
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if name == anchor or lo == hi:
        continue
      goal_n_d = self._encoder_input(obs_td, name, lo, hi).detach()
      z = torch.tanh(self.encoders[name](goal_n_d))
      with torch.no_grad():
        z_anchor = torch.tanh(self.encoders[anchor](anchor_goal_d[lo:hi]))
      out[lo:hi] = self.latent_bc_weight * ((z - z_anchor) ** 2).mean(dim=-1)
    return out

  def auxiliary_loss(self) -> torch.Tensor:
    return self._aux_loss

  def auxiliary_stats(self) -> dict[str, torch.Tensor]:
    if self._aux_loss.numel() == 0:
      return {}
    return {"bc_loss": self._aux_loss.mean().detach()}

  @torch.jit.unused
  def update_normalization(self, obs_td: TensorDict) -> None:
    obs = obs_td["history"][:, -1]
    self.obs_normalizer.update(obs)
    for name, (lo, hi) in zip(
      self._task_names, self.slot_ranges(obs.shape[0]), strict=True
    ):
      if lo == hi:
        continue
      self.goal_normalizers[name].update(obs_td[f"goal_{name}"][lo:hi])
