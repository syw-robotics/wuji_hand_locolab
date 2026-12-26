# Wuji Hand 2 for LocoLab

This [LocoLab external project](https://github.com/syw-robotics/LocoLab/tree/dev-lab3.0#external-projects) adds Wuji Hand 2 models and tasks for fingertip walking, ground rolls, recovery and cube reorientation. Train and play policies with LocoLab’s [Z-RL](https://github.com/syw-robotics/z_rl) entry points.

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

<div align="center">
  <video src="https://github.com/user-attachments/assets/fbfae8d6-8f34-4624-819a-158b95fa364b" width="800" controls></video>
</div>

The [29-second video](docs/media/locomotion.mp4) shows nine simulation rollouts at real-time speed, from fingertip walking to recovery after a side fall. The five-finger walking and ground roll policies receive gravity and angular velocity observations with a 20 ms delay. In the two-finger gaits, the other three fingers curl toward the palm. Both ground rolls stayed within the model’s [joint position limits](docs/locomotion.md#check-a-ground-roll) at every 1 ms physics step in these clips. Some joints still exceeded their motor’s no-load speed.

| Five-finger walking | Two-finger walking | Ground rolls |
| :---: | :---: | :---: |
| ![Hand switching from forward to reverse motion](docs/media/omni.webp)<br>Forward to reverse | ![Upright hand stepping on the index and middle fingers](docs/media/index-middle.webp)<br>Index and middle | ![Hand rolling forward and returning to fingertip support](docs/media/forward-roll.webp)<br>Forward roll |
| ![Hand turning in place on its fingertips](docs/media/pivot.webp)<br>Turn in place | ![Upright hand stepping on the middle and ring fingers](docs/media/middle-ring.webp)<br>Middle and ring | ![Hand rolling sideways and returning to fingertip support](docs/media/side-roll.webp)<br>Side roll |

[More demos and task IDs →](docs/locomotion.md)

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

Playback selects the latest checkpoint for that task. Use `--checkpoint /path/to/model.pt` to select a specific policy.

### Cube

Run `git lfs pull` to fetch the included cube checkpoint. You can play it immediately or train a new policy.

```bash
python scripts/z_rl/play.py --task Reorient-Cube-WujiHand2 --physics newton_mjwarp --num_envs 1 --viz newton_gl --realtime
python scripts/z_rl/train.py --task Reorient-Cube-WujiHand2 --physics newton_mjwarp --num_envs 8192 --max_iterations 5000
```

For browser playback, replace `--viz newton_gl` with `--studio` or `--viser`.

## License

The project uses [BSD-3-Clause](LICENSE). The [hand model](source/wuji_hand_locolab/wuji_hand_locolab/assets/robots/wuji/Hand2/LICENSE) and [locomotion adaptations](docs/locomotion.md#attribution) retain their respective licenses. Code adapted from wuji-mjlab is covered by [Apache-2.0](source/wuji_hand_locolab/licenses/wuji-mjlab/LICENSE) and its [NOTICE](source/wuji_hand_locolab/licenses/wuji-mjlab/NOTICE).
