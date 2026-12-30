"""Policy learners using a differentiable world model."""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import torch
import torch.nn as nn
from tensordict import TensorDict

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.learners.learner_utils import (
  CapturedUpdate,
  _optimize_step,
  build_optimizers,
  graph_state,
)


@dataclass
class BpttPolicyLearnerCfg:
  lr: float = 2e-4
  num_batches: int = 1
  batch_size: int = 4096
  horizon: int = 32
  gamma: float = 1.0
  survival_masking: bool = True
  beta2: float = 0.95  # faster Adam EMA recovery after gradient spikes
  grad_clip_value: float = 0.1  # per-parameter gradient element clipping
  collect_noise: float = 0.0
  """Std of the Gaussian noise added to the actions sent to the simulator in data
  collection (0.1 before upstream 7e94b07); 0 sends the actor's action as is."""
  bf16: bool = True
  """Run the actor of the imagined rollout under bfloat16 autocast (upstream
  d88804a); False keeps it in float32."""
  actor_ema: float = 0.0
  """Decay per actor step of a Polyak average of the actor's weights (PartyMimic's
  ``--pi_ema``, 0.995 there): the checkpoint's actor is the average, the simulator
  keeps collecting with the live actor. 0 keeps no average. Training the G1-D sets
  0.995 unless the command line sets it (``apply_g1d_defaults``)."""
  torque_weight: float = 0.0
  """Cost of the imagined motors' torque in the actor's return, in the form of
  MimicNow's self-clearance cost: each step loses this share of the step's highest
  reward times min(3, the sum over motors of max(0, (load - ``torque_start``) / (1 -
  ``torque_start``))), a load being |torque| / limit (``WorldModelEnv.motor_load``).
  The critic's rewards leave it out, as MimicNow's. 0: no cost. Training the G1-D sets
  0.1 unless the command line sets it (``apply_g1d_practice_defaults``)."""
  torque_start: float = 0.75
  """The load above which ``torque_weight`` costs (HEFT's 0.75)."""


@dataclass
class ActorCriticPolicyLearnerCfg(BpttPolicyLearnerCfg):
  gamma: float = 0.99
  lam: float = 0.95
  critic_lr: float | None = None
  """Learning rate of the critic; None takes ``lr``."""


def gae_returns(
  values: torch.Tensor,
  last_value: torch.Tensor,
  rewards: torch.Tensor,
  dones: torch.Tensor,
  gamma: float,
  lam: float,
) -> torch.Tensor:
  """GAE returns ``A_t + V(s_t)`` of a time-major rollout. A soft done ``p_t``
  discounts the next state by ``(1 - p_t) * gamma``."""
  returns = torch.empty_like(values)
  advantage = 0.0
  next_value = last_value
  for t in reversed(range(values.shape[0])):
    not_done = 1.0 - dones[t]
    delta = rewards[t] + not_done * gamma * next_value - values[t]
    advantage = delta + not_done * gamma * lam * advantage
    returns[t] = advantage + values[t]
    next_value = values[t]
  return returns


class BpttPolicyLearner:
  """Policy Learner using direct Backpropagation Through Time (BPTT)."""

  def __init__(
    self,
    policy: nn.Module,
    wm_env: WorldModelEnv,
    cfg: BpttPolicyLearnerCfg,
    device: str = "cpu",
  ):
    self.actor = policy
    self.wm_env = wm_env
    self.cfg = cfg
    self.actor_params = list(self.actor.parameters())
    self.actor_optimizers = build_optimizers(
      [self.actor], self.cfg.lr, betas=(0.9, self.cfg.beta2), device=device
    )
    self._rollout_actor = (
      torch.compile(self.actor) if torch.device(device).type == "cuda" else self.actor
    )
    self._captured_update = CapturedUpdate(self._update_from, self._graph_state)
    self._ema_params: list[torch.Tensor] | None = None

  @property
  def keeps_ema(self) -> bool:
    return self.cfg.actor_ema > 0

  def update(self, starts: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
    self.actor.train()
    for module in (self.wm_env.dynamics, self.wm_env.representation):
      module.eval()
      module.requires_grad_(False)
    starts = torch.stack(list(starts))
    logs = self._captured_update(starts)
    self._update_ema(starts.shape[0])
    return logs

  @torch.no_grad()
  def _update_ema(self, steps: int) -> None:
    """Move the average toward the live actor by ``steps`` actor steps. It starts
    at the first update, after data-parallel ranks have synced their weights."""
    if not self.keeps_ema:
      return
    live = [p.detach() for p in self.actor.parameters()]
    if self._ema_params is None:
      self._ema_params = [p.clone() for p in live]
      return
    torch._foreach_lerp_(self._ema_params, live, 1.0 - self.cfg.actor_ema**steps)

  @contextlib.contextmanager
  def deployed_weights(self) -> Iterator[None]:
    """Hold the average in the actor's own parameters (in place, so captured
    updates still find them), e.g. to export it."""
    if self._ema_params is None:
      yield
      return
    params = list(self.actor.parameters())
    with torch.no_grad():
      live = [p.detach().clone() for p in params]
      torch._foreach_copy_(params, self._ema_params)
    try:
      yield
    finally:
      with torch.no_grad():
        torch._foreach_copy_(params, live)

  def deployed_state_dict(self) -> dict[str, torch.Tensor]:
    """The actor a checkpoint stores: the live one with its weights replaced by
    the average under ``actor_ema`` (the normalizer statistics stay live)."""
    state = self.actor.state_dict()
    if self._ema_params is not None:
      names = [name for name, _ in self.actor.named_parameters()]
      state.update({n: p.clone() for n, p in zip(names, self._ema_params, strict=True)})
    return state

  def _update_from(self, starts: TensorDict) -> dict[str, torch.Tensor]:
    totals: dict[str, torch.Tensor] = {}
    for start in starts.unbind(0):
      for k, v in self._train_batch(start).items():
        totals[k] = totals[k] + v if k in totals else v
    n = starts.shape[0]
    reward = totals.pop("return") / self.cfg.horizon / n / self.wm_env.representation.dt
    return {"Policy/reward": reward} | {f"Policy/{k}": v / n for k, v in totals.items()}

  def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
    """Imagine one rollout from ``start`` and take one actor step on its return."""
    cfg = self.cfg
    obs = self.wm_env.reset(start)
    ret, aux_loss, survival, torque_cost = 0.0, 0.0, 1.0, 0.0
    rollout: list[TensorDict] = []
    for t in range(cfg.horizon):
      with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda and cfg.bf16):
        actions = self._rollout_actor(obs).float()
      next_obs, reward, term_prob = self.wm_env.step(actions)
      step = {"critic": obs["critic"], "reward": reward, "done": term_prob}
      rollout.append(TensorDict(step, batch_size=reward.shape).detach())
      if cfg.torque_weight > 0:
        cost = self._torque_cost(actions)
        torque_cost = torque_cost + cost.mean().detach()
        reward = reward - cost
      ret = ret + cfg.gamma**t * survival * reward
      aux_loss = aux_loss + getattr(self.actor, "auxiliary_loss", lambda: 0.0)()
      if cfg.survival_masking:
        survival = survival * (1 - term_prob)
      obs = next_obs
    ret = ret + self._bootstrap(obs, survival, term_prob)
    loss = (-ret + aux_loss).mean()
    grad_norm = _optimize_step(
      self.actor_optimizers, loss, self.actor_params, 1.0, cfg.grad_clip_value
    )
    costs = {"torque_cost": torque_cost} if cfg.torque_weight > 0 else {}
    return {
      "return": ret.mean().detach(),
      "grad_norm": grad_norm,
      **costs,
      **self._fit_critic(rollout, obs),
      **getattr(self.actor, "auxiliary_stats", lambda: {})(),
    }

  def _torque_cost(self, actions: torch.Tensor) -> torch.Tensor:
    """``torque_weight``'s cost of the step just imagined with ``actions``."""
    start = self.cfg.torque_start
    over = ((self.wm_env.motor_load(actions) - start) / (1.0 - start)).clamp(min=0.0)
    over = over.sum(-1).clamp(max=3.0)  # an untrained policy overloads every motor
    return self.cfg.torque_weight * self.wm_env.max_step_reward * over

  def _bootstrap(
    self, obs: TensorDict, survival: torch.Tensor, term_prob: torch.Tensor
  ) -> torch.Tensor | float:
    """Value of the rollout's last state, discounted into its return."""
    del obs, survival, term_prob
    return 0.0

  def _fit_critic(
    self, rollout: list[TensorDict], last_obs: TensorDict
  ) -> dict[str, torch.Tensor]:
    """Fit a critic to the rollout after the actor step."""
    del rollout, last_obs
    return {}

  def _graph_state(self) -> list[torch.Tensor]:
    """What the captured update reads that Python can rebind."""
    wm = self.wm_env
    modules = [self.actor, wm.dynamics, wm.representation]
    return graph_state(modules, self.actor_optimizers)


class ActorCriticPolicyLearner(BpttPolicyLearner):
  """Actor-critic variant that adds a critic bootstrap and GAE critic update."""

  def __init__(
    self,
    policy: nn.Module,
    critic: nn.Module,
    wm_env: WorldModelEnv,
    cfg: ActorCriticPolicyLearnerCfg,
    device: str = "cpu",
  ):
    super().__init__(policy, wm_env, cfg, device)
    self.critic = critic
    critic_lr = self.cfg.lr if self.cfg.critic_lr is None else self.cfg.critic_lr
    self.critic_optimizers = build_optimizers([critic], critic_lr, device=device)
    self._v_max = self.wm_env.max_step_reward / (1 - self.cfg.gamma)

  def _bootstrap(
    self, obs: TensorDict, survival: torch.Tensor, term_prob: torch.Tensor
  ) -> torch.Tensor:
    self.critic.requires_grad_(False)
    value = self.critic(obs["critic"]).clamp(max=self._v_max).squeeze(-1)
    alive = survival if self.cfg.survival_masking else 1.0 - term_prob
    return self.cfg.gamma**self.cfg.horizon * value * alive

  def _fit_critic(
    self, rollout: list[TensorDict], last_obs: TensorDict
  ) -> dict[str, torch.Tensor]:
    steps = torch.stack(rollout)
    with torch.no_grad():
      values = self.critic(steps["critic"])
      last_value = self.critic(last_obs["critic"])
    returns = gae_returns(
      values,
      last_value,
      steps["reward"].unsqueeze(-1),
      steps["done"].unsqueeze(-1),
      self.cfg.gamma,
      self.cfg.lam,
    ).clamp(max=self._v_max)
    obs, returns = steps["critic"].flatten(0, 1), returns.flatten(0, 1)
    perm = torch.randperm(len(returns) // 4 * 4, device=returns.device)
    self.critic.requires_grad_(True)
    losses = []
    for _ in range(5):
      for idx in perm.view(4, -1):
        loss = (returns[idx] - self.critic(obs[idx])).pow(2).mean()
        _optimize_step(
          self.critic_optimizers, loss, self.critic.parameters(), max_norm=1.0
        )
        losses.append(loss.detach())
    return {"value_function": torch.stack(losses).mean()}

  def _graph_state(self) -> list[torch.Tensor]:
    return super()._graph_state() + graph_state([self.critic], self.critic_optimizers)
