# wuji_hand_locolab

A [LocoLab](https://github.com/syw-robotics/LocoLab) external project for in-hand manipulation with [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and [Z-RL](https://github.com/syw-robotics/z_rl). The right Wuji Hand 2 rotates a 54 mm cube to a sequence of random target orientations.

![The included policy in simulation (left) and on the real hand (right)](media/reorient_real_vs_sim.gif)

The included policy reached all 1,000 targets in [wuji-mjlab simulation](logs/z_rl/wuji_hand2_cube_reorient/2026-12-02_06-07-23_newton_mjwarp_reorient_mocappitch_seed1_5090x1/eval_wuji_mjlab.json) and completed 87 consecutive reorientations on the real hand. [Full video](media/reorient_real_vs_sim.mp4) · [LocoLab playback](logs/z_rl/wuji_hand2_cube_reorient/2026-12-02_06-07-23_newton_mjwarp_reorient_mocappitch_seed1_5090x1/videos/play/rollout.mp4)

## Installation

Activate the Python 3.12 uv environment with Isaac Lab 3.1 (`main` at `19dd25953fe`), LocoLab (`dev-lab3.0`) and Z-RL installed. Run all commands from this repository's root.

```bash
uv pip install --no-deps -e source/wuji_hand_locolab
```

If task registration reports a missing `cv2` module, run `uv pip install opencv-python-headless`.

## Train and Play

Training and playback use Torch and Newton MJWarp. Checkpoints are saved under `logs/z_rl/wuji_hand2_cube_reorient/`.

```bash
# Train
python scripts/z_rl/train.py --task Reorient-Cube-WujiHand2 --physics newton_mjwarp --num_envs 8192 --max_iterations 5000

# Play the latest checkpoint
python scripts/z_rl/play.py --task Reorient-Cube-WujiHand2 --physics newton_mjwarp --num_envs 1 --viz newton_gl --real-time

# Play in a browser with Studio or Viser
python scripts/z_rl/play.py --task Reorient-Cube-WujiHand2 --num_envs 16 --studio
python scripts/z_rl/play.py --task Reorient-Cube-WujiHand2 --num_envs 16 --viser
```

Open the URL printed in the terminal. To show the target orientation above the hand, enable **Layers → Target cube** in Studio or **Controls → debug_viz → target_cube** in Viser. This requires LocoLab with `extend_viewer_mjcf` and debug layer support.

To play the included checkpoint even after training a new policy, specify its run directory.

## Export to wuji-mjlab

Export the latest checkpoint for [wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab). The command writes `policy.onnx` and `config.json` to the run's `exported/` directory.

```bash
python scripts/z_rl/play.py --task Reorient-Cube-WujiHand2 --export_onnx
```

## License

This project uses the [BSD-3-Clause license](LICENSE). Task code adapted from wuji-mjlab is covered by [Apache-2.0](source/wuji_hand_locolab/licenses/wuji-mjlab/LICENSE) and its [NOTICE](source/wuji_hand_locolab/licenses/wuji-mjlab/NOTICE). The Wuji Hand 2 model from wuji-description uses the [MIT license](source/wuji_hand_locolab/wuji_hand_locolab/assets/robots/wuji/Hand2/LICENSE).
