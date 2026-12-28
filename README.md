# Wuji Hand 2 for LocoLab

This [LocoLab external project](https://github.com/syw-robotics/LocoLab/tree/dev-lab3.0#external-projects) adds Wuji Hand 2 models and tasks for fingertip walking, jumping, balance, cube pushing, ground rolls, recovery and cube reorientation. Train and play policies with LocoLab’s [Z-RL](https://github.com/syw-robotics/z_rl) entry points.

[Installation](#installation) · [Train and play](#train-and-play) · [Locomotion tasks](docs/locomotion.md#task-catalog) · [Record a rollout](docs/locomotion.md#record-a-rollout)

## Hand locomotion

### Omnidirectional walking

<div align="center">
  <video src="https://github.com/user-attachments/assets/bca0ca77-ca50-4502-923b-b84d24e4afc7" width="800" controls></video>
</div>

**Left** · Jiang Xiangrui’s desk recording &nbsp; **Right** · Omni in simulation with a 20 ms IMU delay

The hand advances, pauses, backs away and turns. We chose [six simulation commands](logs/z_rl/wuji_hand2_omni/2026-12-28_demo/desk.csv) by eye to match the sequence. Both videos run at real speed. The policy drives 16 seconds of motion. During the two stops (4 seconds total), the controller ignores policy output and holds a saved stance.

This comparison is qualitative. We have no synchronized command log or verified checkpoint ID from the hardware run.

[Watch the 20 s video](docs/media/omni-comparison.mp4) · [Inference weights](logs/z_rl/wuji_hand2_omni/2026-12-28_demo/model_15.pt) · [Candidate 15 training history](docs/evaluation.md#checkpoint-provenance) · [Replay](docs/locomotion.md#replay-the-walking-demo) · [Tracking and contact](docs/evaluation.md#walking-and-stopping)

### Simulation gallery

| Walking an arc | Pushing a cube | Waving |
| :---: | :---: | :---: |
| ![Omni follows a gentle curve](docs/media/omni.webp) | ![The hand walks forward and pushes a free cube](docs/media/push-cube.webp) | ![The index finger rises twice](docs/media/wave.webp) |

[All 12 motions at real speed](docs/media/locomotion.mp4) · [Seven training tasks](docs/locomotion.md#task-catalog) · [Checkpoints and stress tests](docs/evaluation.md)

<details>
<summary>Balance, two-finger walking, recovery, rolls and jumps</summary>

| Fingertip dips | Side sway | Two-finger walk |
| :---: | :---: | :---: |
| ![Fingertip dips](docs/media/dip.webp) | ![Side sway](docs/media/sway.webp) | ![Index and middle fingers alternate](docs/media/index-middle.webp) |
| **Self-righting** | **Forward roll** | **Side roll** |
| ![Recovering from a side fall](docs/media/recovery.webp) | ![Forward ground roll](docs/media/forward-roll.webp) | ![Side ground roll](docs/media/side-roll.webp) |
| **Vertical jump** | **Forward jump** | **Jump turn** |
| ![Vertical jump](docs/media/jump.webp) | ![Forward jump](docs/media/long-jump.webp) | ![Jump turn](docs/media/jump-turn.webp) |

These are single simulation trials. The rolls remain sensitive to contact and motor randomization. Some motions exceed motor no-load speed in simulation.

</details>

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
