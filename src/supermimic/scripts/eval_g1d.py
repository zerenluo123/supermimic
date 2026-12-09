"""Benchmark every kept checkpoint of a G1-D run (``--runner.keep-checkpoints``).

Builds one benchmark env per ruler and reuses it for every goal mode; writes
``<run>/eval_<tag>_<ruler><mode>.csv`` (one row per checkpoint) and
``checkpoints/<step>/eval_<tag>_<ruler><mode>.json`` (summary + per-clip results),
where ``<mode>`` is empty for the full goal and ``_<mode>`` for another mode.
Evaluated checkpoints are skipped, so it can be re-run or left watching.

  uv run src/supermimic/scripts/eval_g1d.py --run-dir logs/.../<time> \\
    --motion-file 'data/lafan1_g1d_v3/*.npz' --tag lafan --watch
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import tyro

COLS = (
  "step",
  "eval_at",
  "norm_return",
  "step_weighted",
  "return_full_clip",
  "n_failed",
  "col_err_mean_cm",
  "col_err_p99_cm",
  "xy_err_mean_cm",
  "upper_err_mean_cm",
  "joint_err_mean",
  "upper_world_err_mean_cm",
  "wrist_world_err_mean_cm",
  "palm_world_err_mean_cm",
  "fail_rules",
  "failed",
)


def main(
  run_dir: Path,
  motion_file: str,
  tag: str,
  rulers: tuple[str, ...] = ("soft",),
  modes: tuple[str, ...] = (),
  device: str = "cuda:0",
  num_envs: int = 1024,
  watch: bool = False,
  every: int = 1,
  steps: tuple[str, ...] = (),
  stop_file: Path | None = None,
  wrist_payload: float = 0.0,
  lift_holds_payload: bool = False,
  hands: str = "",
  self_collision: str = "",
) -> None:
  """``--rulers``: the default training rule (``soft``) by default, ``strict`` the
  other one; ``public`` / ``public_nocol`` (the 0.5 m chassis rule of the old
  Reproduced reports) only for those comparisons.
  ``--modes``: the goal modes to score (``C.GOAL_MODES``); by default those the run
  trained on (``--runner.g1d-goal-modes``), or the full goal.
  ``--steps``: only these checkpoints (directory names, e.g. ``00060000``).
  ``--stop-file``: with ``--watch``, stop once this file exists (training wrote it
  when it finished) and every checkpoint is evaluated.
  ``--wrist-payload``: kg added at each wrist link's center of mass in every env (the
  policy is not told); score it under its own ``--tag``. ``--lift-holds-payload``:
  the column's feed-forward carries that load too (``benchmark_env_cfg``).
  ``--hands``: ``dex3``, ``sharpa_wave``, ``wuji_glove`` (the simulation
  platform's Sharpa Wave or gloved Wuji hands) or ``platform_wuji_glove`` (``load_spec``; the column then holds
  them); by default those the run trained with (``--runner.g1d-hands``). Score
  other hands under their own ``--tag``. ``--self-collision``: ``on`` or ``off``
  whatever the run trained with (``benchmark_env_cfg``); by default the run's own.
  Score it under its own ``--tag``."""
  import mjlab.tasks  # noqa: F401
  import numpy as np
  import torch

  import supermimic.tasks  # noqa: F401
  from supermimic.g1d.benchmark import (
    RULERS,
    checkpoint_plant,
    lift_feed_forward,
    load_actor,
    make_benchmark_env,
    run_benchmark,
    summarize,
    wrist_masses,
  )
  from supermimic.scripts.train_utils import setup_device

  setup_device(device)
  from mjlab.tasks.tracking.mdp.commands import _resolve_motion_file

  files = _resolve_motion_file(motion_file)
  if len(files) == 1 and Path(files[0]).is_dir():  # a packed directory
    num_clips = len(np.load(Path(files[0]) / "motion_ends.npy"))
  else:
    num_clips = len(files)
  # Every checkpoint of a run trained on the same plant (load_actor checks it).
  first = next(iter(sorted(run_dir.glob("checkpoints/*/run.json"))), None)
  if first is None:
    raise SystemExit(f"{run_dir}: no checkpoint with run.json yet")
  plant = checkpoint_plant(first.parent)
  trained_cfg = json.loads(first.read_text())["runner_cfg"]
  if not modes:
    modes = tuple(trained_cfg.get("g1d_goal_modes") or ("full",))
  hands = hands or trained_cfg.get("g1d_hands", "dex3")
  if self_collision not in ("", "on", "off"):
    raise SystemExit(f"--self-collision is on or off, not {self_collision!r}")
  collide = None if not self_collision else self_collision == "on"
  envs = {
    name: make_benchmark_env(
      motion_file,
      RULERS[name],
      min(num_envs, num_clips),
      device,
      plant,
      wrist_payload,
      lift_holds_payload,
      hands,
      collide,
    )
    for name in rulers
  }
  for name, env in envs.items():
    m = wrist_masses(env).reshape(-1, 2)
    print(
      f"[eval] {name}: wrist masses (kg) left {m[:, 0].min():.4f}-{m[:, 0].max():.4f}, "
      f"right {m[:, 1].min():.4f}-{m[:, 1].max():.4f}",
      flush=True,
    )
    ff = lift_feed_forward(env).reshape(-1, 2)
    print(
      f"[eval] {name}: lift feed-forward (N) {ff[:, 0].min():.2f}-{ff[:, 0].max():.2f}, "
      f"{ff[:, 1].min():.2f}-{ff[:, 1].max():.2f}",
      flush=True,
    )
  # One csv per ruler and mode, the full goal's under the ruler's name alone.
  runs = {
    (name, mode): f"{tag}_{name}" + ("" if mode == "full" else f"_{mode}")
    for name in rulers
    for mode in modes
  }
  csvs = {key: run_dir / f"eval_{stem}.csv" for key, stem in runs.items()}
  done: dict[tuple[str, str], set[str]] = {}
  for key, csv in csvs.items():
    if not csv.exists():
      csv.write_text(",".join(COLS) + "\n")
    lines = csv.read_text().splitlines()
    if lines[0] != ",".join(COLS):
      raise SystemExit(f"{csv}: written with other columns; evaluate under a new --tag")
    done[key] = {line.split(",")[0] for line in lines[1:]}
  while True:
    # Snapshot before scanning: if training finishes during this pass, scan once
    # more so its final checkpoint cannot be missed.
    stopping = stop_file is not None and stop_file.exists()
    ckpts = sorted(
      p
      for p in (run_dir / "checkpoints").glob("*")
      if (p / "actor.pt").exists() and (p / "run.json").exists()
    )
    ckpts = [c for i, c in enumerate(ckpts) if i % every == 0]
    if steps:
      ckpts = [c for c in ckpts if c.name in steps]
    for ckpt in ckpts:
      for (name, mode), stem in runs.items():
        if ckpt.name in done[name, mode]:
          continue
        t0 = time.time()
        env = envs[name]
        actor, rep, history = load_actor(ckpt, env, device)
        clips, pooled = run_benchmark(actor, rep, history, env, mode)
        s = summarize(clips, pooled)
        row = [
          ckpt.name,
          time.strftime("%Y-%m-%d %H:%M:%S"),
          f"{s['mean_norm_return']:.4f}",
          f"{s['step_weighted_norm_return']:.4f}",
          f"{s['return_full_clip']:.4f}",
          s["failed"],
          f"{100 * s['col_err_mean']:.3f}",
          f"{100 * s['col_err_p99']:.3f}",
          f"{100 * s['xy_err_mean']:.2f}",
          f"{100 * s['upper_err_mean']:.2f}",
          f"{s['joint_err_mean']:.4f}",
          f"{100 * s['upper_world_err_mean']:.2f}",
          f"{100 * s['wrist_world_err_mean']:.2f}",
          f"{100 * s['palm_world_err_mean']:.2f}",
          " ".join(f"{k}:{v}" for k, v in s["fail_rule_counts"].items() if v),
          "|".join(s["failed_clips"]),
        ]
        with open(csvs[name, mode], "a") as f:
          f.write(",".join(str(x) for x in row) + "\n")
        out = {
          "summary": s,
          "wrist_payload": wrist_payload,
          "lift_holds_payload": lift_holds_payload or hands != "dex3",
          "hands": hands,
          "self_collision": bool(plant.get("self_collision"))
          if collide is None
          else collide,
          "clips": [asdict(c) for c in clips],
        }
        (ckpt / f"eval_{stem}.json").write_text(json.dumps(out, indent=1))
        print(
          f"[eval] {ckpt.name} {tag}/{name}{'' if mode == 'full' else '/' + mode}: "
          f"return {s['mean_norm_return']:.4f}, "
          f"failed {s['failed']}/{s['clips']}, column {100 * s['col_err_mean']:.2f} cm "
          f"({time.time() - t0:.0f} s)",
          flush=True,
        )
        done[name, mode].add(ckpt.name)
        del actor
        torch.cuda.empty_cache()
    if not watch or stopping:
      break
    time.sleep(60)


if __name__ == "__main__":
  tyro.cli(main)
