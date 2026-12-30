# SuperMimic

[Project page](https://supermimic.github.io) | [Paper](https://arxiv.org/abs/2610.28480)

SuperMimic trains a humanoid whole-body motion tracker with one differentiable world model, built on [mjlab](https://github.com/mujocolab/mjlab).

## Setup

Install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone both repos as siblings:

```bash
mkdir supermimic_ws && cd supermimic_ws
git clone git@github.com:HybridRobotics/supermimic.git
git clone git@github.com:HybridRobotics/mjlab_research.git
cd supermimic
```

## Usage

Available task IDs:

- `SuperMimic-GenCoord-G1` — generalized coordinates representation
- `SuperMimic-MaxCoord-G1` — maximal coordinates representation

Train a world model and policy:

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> uv run src/supermimic/scripts/train.py \
  <TASK_ID> --runner.run_name <description>
```

Play back a trained model:

```bash
uv run src/supermimic/scripts/play.py \
  <TASK_ID> --wandb-path <RUN_PATH>
```

## G1-D training recipes

`train.py SuperMimic-GenCoord-G1D` with no recipe flags trains the current
default recipe. Each earlier default is tagged; check out its tag and run the same
command to retrain it.

| Tag | Default recipe | Reference run |
|---|---|---|
| `g1d-v0.1.0` | Dex3 hands; the actor reads the column velocity; hidden wrist payload up to 2 kg; palm kernel 0.5 | job 26325, step 70k (code 236b744, the same recipe set by flags) |
| `g1d-v0.2.0` | as `g1d-v0.1.0`, on the simulation platform's Sharpa Wave hands, with an actor that does not read the column velocity | job 32053, step 70k (code 644a57b, the same recipe set by flags) |
| `g1d-v0.3.0` | as `g1d-v0.2.0`, on the simulation platform's robot with its Wuji glove hands as one model (colliding hands, the platform's wider shoulder and elbow ranges) and self-collision; on the real robot's body sysid (chassis dead time and accel / decel limits, drawn per episode; the column commanded by height; the waist's gains) with the chassis lag stepped exactly and the waist speed limited to 5 rad/s; the actor builds its goal from odometry 4-6 control steps late, with noise of 0.05 on it | job 38889, step 90k (code 0d7c655, the same recipe set by flags, on the 1349 h library with the chassis replanned to the real robot's accel limits, `-sysidbase`) |
| `g1d-v0.4.0` | as `g1d-v0.3.0`, practising failures as [MimicNow](https://github.com/wangyenjen/MimicNow) does (`supermimic/mimicnow/`): resets go to the segments where the policy falls or, played through the whole library in the world model from 55% of the run on, nearly fails (`--runner.mimicnow.*`), in episodes of up to 20 s; the actor pays for motor torque above 75% of the limit (`--runner.policy.torque-weight` 0.1) | jobs 124804 and 124805 (seeds 1 and 2), step 90k (the same recipe set by flags, on the 2449 h library `-sysidbase-armclean1`, four cards) |

On a later tag, `--runner.mimicnow.failure-resets False --runner.policy.torque-weight 0`
trains the `g1d-v0.3.0` recipe again. With these, `--runner.g1d-hands sharpa_wave
--runner.g1d-self-collision False --runner.g1d-body-sysid False
--runner.g1d-waist-vel-limit 0
--runner.g1d-odometry-delay "(0,0)" --runner.g1d-goal-noise 0` trains the `g1d-v0.2.0`
recipe again, and with `--runner.g1d-hands dex3 --runner.g1d-actor-column-vel True`
for its hands the `g1d-v0.1.0` recipe. Saved checkpoints always load with the
settings they were trained with.

`--runner.g1d-odometry-noise` (default True) is the error put on the robot's own position
while training, up to 5 cm and 0.05 rad every step. Set it by how well the robot will know
its position. Both kinds at step 90k in simulation (two seeds each unless noted, whole-body
goal unless noted):

| | True (default) | False |
|---|---|---|
| Failures at 2 kg, position exact (13,964 runs, both goal modes) | 21, 22 | 16, 17 |
| Palm error at 2 kg, position exact | 2.5 cm | 1.6 cm |
| Failures at 2 kg, position misread by up to 5 cm once a second (both goal modes) | 42, 40 | 94 (one seed) |
| Chassis after standing 1 minute without a position | 0.8 m | 3.3 m (one seed) |

So: True on the wheels' odometry or where the position may drop out, False where it is good
to about 2 cm all the time, as from a tracker.

On four cards: `torchrun --standalone --nproc-per-node 4 src/supermimic/scripts/train.py
SuperMimic-GenCoord-G1D --motion-file <library> --env.commands.motion.shard-motions True
--env.commands.motion.half-precision-motions True --runner.mimicnow.screen-trial 1100
--runner.max-iterations 120001 --runner.keep-checkpoints True`. The screening needs the
most memory of the run; `screen-trial` tries one early, so that a card too small for it
stops the run at once. Take step 90k: later ones fail about as rarely, but the two runs
without the odometry noise had learned to jerk the column by step 120k.

## G1-D offline replay

Record a kept checkpoint once, in parallel on a GPU (no rendering):

```bash
uv run src/supermimic/scripts/record_g1d.py \
  --checkpoint-dir <run>/checkpoints/00060000 \
  --motion-file 'data/lafan1_g1d_v3/*.npz' --eval-tag lafan \
  --output-dir runs/replay_00060000/lafan --num-envs 128
```

For BONES use `--motion-file data/bones_v4_eval2000 --eval-tag bones2000`
and a separate output directory. Repeating the command resumes completed clips;
different weights, motion file metadata, or recording code require a new directory.
The cache contains an `index.json` and one compressed `.npz` per clip. It stores
float32 joint poses for the simulator, reference and closed-loop world model,
plus step errors and rewards, not meshes or video. Each frame uses 281 bytes
before compression (21 joints × 3 poses × 4 bytes plus metrics). Recording runs
without observation/action/reset noise and continues after failures.

Play from disk without running a policy or GPU simulation:

```bash
uv run src/supermimic/scripts/play_g1d_replay.py \
  --replay-dir runs/replay_00060000/lafan \
  --visual-mesh-dir data/g1d_visual_meshes --port 8080
```

The existing `play.py SuperMimic-GenCoord-G1D` also accepts `--replay-dir` and
`--port`. Omit `--visual-mesh-dir` to use the shipped collision meshes. Original
visual meshes and both ghosts are drawn on every playback frame; mesh complexity
and network/browser speed still affect rendering. Only the selected clip is
decompressed in memory. No client connected means playback stays idle.

The panel supports filtering, failed clips, previous/next clip, automatic next,
pause, forward/backward step, speed, a frame slider, jump to first failure,
camera follow and ghost visibility. Scrubbing pauses playback. Frame 0 is the
initial pose; frame N is the post-step pose after N control steps. Training
errors use that step's pre-advance reference, matching the original rules.
The failure frame is included in playback. Switching **End clip on failure**
off reveals the already-recorded recovery without recomputing anything.
The benchmark table retains the original evaluation results; the separately
labelled recording failure marker comes from this trajectory starting at frame 0.
Non-finite world-model predictions are hidden, and non-finite simulator states
end the recording with an explicit truncation marker.

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).
