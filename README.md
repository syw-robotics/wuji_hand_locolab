# Wuji Hand 2 for LocoLab

A [LocoLab external project](https://github.com/syw-robotics/LocoLab/tree/dev-lab3.0#external-projects) for Wuji Hand 2. Seven locomotion tasks cover walking, jumping, balance, pushing, ground rolls and recovery. Cube reorientation uses a fixed mount. All tasks use LocoLab’s [Z-RL](https://github.com/syw-robotics/z_rl) entry points.

[Install](#installation) · [Replay a demo](#replay-a-demo) · [Train from scratch](#train-from-scratch) · [Tasks and presets](docs/locomotion.md#task-catalog) · [Evaluation](docs/evaluation.md)

## Hand locomotion

### Omnidirectional walking

<div align="center">
  <video src="https://github.com/user-attachments/assets/bca0ca77-ca50-4502-923b-b84d24e4afc7" width="800" controls></video>
</div>

**Left** · Jiang Xiangrui’s hardware recording &nbsp; **Right** · Omni simulation with a 20 ms IMU observation delay

The comparison uses [six velocity commands](logs/z_rl/wuji_hand2_omni/2026-12-28_demo/desk.csv) chosen by eye. Both clips run at real speed. The hardware recording has no synchronized commands or verified checkpoint ID, so the comparison is visual only.

The [bundled policy](logs/z_rl/wuji_hand2_omni/2026-12-28_demo/model_15.pt) drives 16 seconds of motion. Its controller holds a saved pose during the four seconds of stops. **New training runs keep the policy in control during stops and landings.** The gallery shows earlier checkpoints with their saved settings.

[Watch the comparison](docs/media/omni-comparison.mp4) · [Replay the sequence](docs/locomotion.md#replay-the-walking-demo) · [Checkpoint provenance](docs/evaluation.md#checkpoint-provenance) · [Tracking and contact](docs/evaluation.md#walking-and-stopping)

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

Follow the [LocoLab installation guide](https://github.com/syw-robotics/LocoLab/blob/dev-lab3.0/README.md#-installation) with Python 3.12, Isaac Lab 3.1 (`19dd25953fe`), Z-RL and [LocoLab `2f359c1`](https://github.com/syw-robotics/LocoLab/tree/2f359c160850fc70373e285c6355181b1521430e). Activate the environment and install the extension from this repository’s root.

```bash
uv pip install --no-deps -e source/wuji_hand_locolab
```

LocoLab discovers the tasks through the `locolab.tasks` entry point. Keep `uv` on `PATH` for the first run. LocoLab uses [assetx](docs/locomotion.md#assets) to convert the selected hand model and cache it for subsequent runs.

## Train and play

### Replay a demo

Fetch the bundled weights with Git LFS. Keep each model beside its `params/env.yaml`. This example opens the interactive viewer with sampled commands.

```bash
run=logs/z_rl/wuji_hand2_omni/2026-12-28_demo
git lfs pull --include="$run/model_15.pt"
python -m locolab.entrypoints.z_rl.play --task Velocity-Omni-WujiHand2 \
    --checkpoint "$run/model_15.pt" --physics newton_mjwarp --num_envs 1 --viz newton_gl --realtime
```

Use the [recorder](docs/locomotion.md#replay-the-walking-demo) for the exact simulation commands in the video. Forward, reverse, sideways and turning motions use [one policy with different commands](docs/locomotion.md#demo-commands).

### Train from scratch

```bash
python -m locolab.entrypoints.z_rl.train --task Velocity-Omni-WujiHand2 \
    --physics newton_mjwarp --num_envs 3072 --seed 89 --viz none --logger tensorboard
```

Select the new run’s `model_5800.pt` with `--checkpoint` when playing it. See [training recipes](docs/locomotion.md#train-and-play) for other tasks and [evaluation](docs/evaluation.md#reproduce-a-measurement) for matched rollouts.

### Cube

Run `git lfs pull` to fetch the included cube checkpoint. You can play it immediately or train a new policy.

```bash
python scripts/z_rl/play.py --task Reorient-Cube-WujiHand2 --physics newton_mjwarp --num_envs 1 --viz newton_gl --realtime
python scripts/z_rl/train.py --task Reorient-Cube-WujiHand2 --physics newton_mjwarp --num_envs 8192 --max_iterations 5000
```

For browser playback, replace `--viz newton_gl` with `--studio` or `--viser`.

## License

The project uses [BSD-3-Clause](LICENSE). The [hand model](source/wuji_hand_locolab/wuji_hand_locolab/assets/robots/wuji/Hand2/LICENSE) and [locomotion adaptations](docs/locomotion.md#attribution) retain their respective licenses. Code adapted from wuji-mjlab is covered by [Apache-2.0](source/wuji_hand_locolab/licenses/wuji-mjlab/LICENSE) and its [NOTICE](source/wuji_hand_locolab/licenses/wuji-mjlab/NOTICE).
