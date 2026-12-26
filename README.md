# Wuji Hand 2 for LocoLab

This [LocoLab external project](https://github.com/syw-robotics/LocoLab/tree/dev-lab3.0#external-projects) adds Wuji Hand 2 models and tasks for fingertip walking, jumping, balance, cube pushing, ground rolls, recovery and cube reorientation. Train and play policies with LocoLab’s [Z-RL](https://github.com/syw-robotics/z_rl) entry points.

[Installation](#installation) · [Train and play](#train-and-play) · [Locomotion tasks](docs/locomotion.md#task-catalog) · [Record a rollout](docs/locomotion.md#record-a-rollout)

## Hand locomotion

### Omnidirectional walking

<div align="center">
  <video src="https://github.com/user-attachments/assets/5a28d2b0-3ef9-477a-9bb3-07d2e35689ca" width="800" controls></video>
</div>

**Left** · Hardware on a desk and carpet &nbsp; **Right** · Simulation with a 20 ms IMU delay

The two camera angles show the same 20-second policy rollout. The hardware clips are visual references. They have no synchronized command logs or confirmed checkpoint ID.

[Full video (40 s)](docs/media/omni-comparison.mp4) · [Checkpoint](logs/z_rl/wuji_hand2_omni/2026-12-23_14-11-15_newton_mjwarp/model_3700.pt) · [Replay instructions](docs/locomotion.md#replay-the-walking-demo)

### Simulation gallery

[Watch all 12 motions](docs/media/locomotion.mp4) · [Checkpoints and evaluation](docs/evaluation.md) · [Seven training tasks](docs/locomotion.md#task-catalog)

Each clip shows a policy running in simulation. Only the comparison above includes hardware footage.

| Jump turn | Cube push | Two-finger walk |
| :---: | :---: | :---: |
| ![The hand rotates in flight and lands on the fingertips](docs/media/jump-turn.webp) | ![The hand approaches and pushes a free cube](docs/media/push-cube.webp) | ![Upright walking on index and middle fingers](docs/media/index-middle.webp) |
| **Forward roll** | **Index wave** | **Side roll** |
| ![A forward ground roll over the palm](docs/media/forward-roll.webp) | ![Two lifts of the index finger with ground support](docs/media/wave.webp) | ![A sideways ground roll and return to stance](docs/media/side-roll.webp) |
| **Forward jump** | **Omnidirectional walk** | **Self-righting** |
| ![A forward jump from a fingertip stance](docs/media/long-jump.webp) | ![The hand follows a curved path on five fingers](docs/media/omni.webp) | ![The hand recovers from a side fall](docs/media/recovery.webp) |
| **Fingertip dips** | **Vertical jump** | **Side sway** |
| ![The mount lowers and rises twice](docs/media/dip.webp) | ![A vertical hop and landing](docs/media/jump.webp) | ![Two cycles of lateral tilt on the fingertips](docs/media/sway.webp) |

## Cube reorientation

<div align="center">
  <video src="https://github.com/user-attachments/assets/954cfa15-1033-4de7-aac1-f6ad0cff046b" width="600" controls></video>
  <video src="https://github.com/user-attachments/assets/f2cd47ab-2110-4b9e-808f-fa26ad7a44f8" width="200" controls></video>
</div>

## Installation

Follow the [LocoLab installation guide](https://github.com/syw-robotics/LocoLab/blob/dev-lab3.0/README.md#-installation) to set up Isaac Lab 3.1 (`main` at `19dd25953fe`), Z-RL and LocoLab in a Python 3.12 environment. Activate that environment, then install this extension from the repository root.

```bash
uv pip install --no-deps -e source/wuji_hand_locolab
```

LocoLab discovers the tasks through the `locolab.tasks` entry point. Keep `uv` on `PATH` for the first run. LocoLab uses [assetx](docs/locomotion.md#assets) to convert the selected hand model and cache it for subsequent runs.

## Train and play

### Locomotion

[Play the walking demo](docs/locomotion.md#replay-the-walking-demo) or train your own policy with any [locomotion task ID](docs/locomotion.md#task-catalog).

```bash
task=Velocity-Omni-WujiHand2
python -m locolab.entrypoints.z_rl.train --task "$task" --physics newton_mjwarp --num_envs 4096
python -m locolab.entrypoints.z_rl.play --task "$task" --physics newton_mjwarp --num_envs 1 --viz newton_gl --realtime
```

Forward, reverse, sidestepping and turning use [different velocity commands](docs/locomotion.md#demo-commands) with the same Omni policy. Playback selects the latest checkpoint for the chosen task and preset. Use `--checkpoint /path/to/model.pt` to select a specific policy.

### Cube

Run `git lfs pull` to fetch the included cube checkpoint. You can play it immediately or train a new policy.

```bash
python scripts/z_rl/play.py --task Reorient-Cube-WujiHand2 --physics newton_mjwarp --num_envs 1 --viz newton_gl --realtime
python scripts/z_rl/train.py --task Reorient-Cube-WujiHand2 --physics newton_mjwarp --num_envs 8192 --max_iterations 5000
```

For browser playback, replace `--viz newton_gl` with `--studio` or `--viser`.

## License

The project uses [BSD-3-Clause](LICENSE). The [hand model](source/wuji_hand_locolab/wuji_hand_locolab/assets/robots/wuji/Hand2/LICENSE) and [locomotion adaptations](docs/locomotion.md#attribution) retain their respective licenses. Code adapted from wuji-mjlab is covered by [Apache-2.0](source/wuji_hand_locolab/licenses/wuji-mjlab/LICENSE) and its [NOTICE](source/wuji_hand_locolab/licenses/wuji-mjlab/NOTICE).
