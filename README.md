# wuji_hand_locolab

This is a [LocoLab](https://github.com/syw-robotics/LocoLab) external project for in-hand manipulation with [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and [Z-RL](https://github.com/syw-robotics/z_rl). 



<div align="center">
  <video src="https://github.com/user-attachments/assets/c875ab9b-feaf-490d-b006-cffbb33bb797" width="600" controls></video>
</div>

<div align="center">
  <video src="https://github.com/user-attachments/assets/f2cd47ab-2110-4b9e-808f-fa26ad7a44f8" width="400" controls></video>
</div>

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
