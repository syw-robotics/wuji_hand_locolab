# Wuji Hand 2 locomotion

[Install the extension](../README.md#installation) · [Choose a task](#task-catalog) · [Train and play](#train-and-play) · [Record a rollout](#record-a-rollout) · [Score a rollout](evaluation.md#contact-and-tracking) · [Assets](#assets)

## Task catalog

See the [simulation gallery](../README.md#simulation-gallery) and [checkpoint evaluations](evaluation.md) for the policies behind the clips.

Use the training ID for both training and playback. LocoLab selects the matching `-Play` environment for inference. Pass the same `presets=` selection to training, playback and recording. The first option in each row is the default.

| Training ID | Objective | Presets |
| --- | --- | --- |
| `Velocity-Omni-WujiHand2` | Track body-frame velocity on five fingertips | Full range by default, `staged` for a three-stage curriculum |
| `Velocity-Biped-WujiHand2` | Alternate two supporting fingers with the other three curled | `im` for index and middle, `mr` for middle and ring |
| `Jump-WujiHand2` | Push off the floor and land on the fingertips | Vertical by default, `long` for forward travel, `turn` for rotation |
| `Balance-WujiHand2` | Maintain support through two cycles of height, tilt or finger motion | Dips by default, `sway` for lateral tilt, `wave` for lifting the index finger |
| `Push-Cube-WujiHand2` | Walk up to a free cube and push it along the ground | — |
| `Flip-WujiHand2` | Roll over the palm and regain fingertip support | `forward` or `side` |
| `Recovery-Side-WujiHand2` | Stand up from a side fall | — |

Each finger pair, jump target, balance target and roll axis has its own experiment directory. Omni uses one policy for all directions. Roll [training options](#training-options) change the learning setup without adding task IDs.

## Train and play

[Install the extension](../README.md#installation) and run the commands below from the repository root. Locomotion uses LocoLab’s Z-RL entry points. Use the experiment directory printed at startup to locate the weights.

### Train Omni and the ground rolls from scratch

Run each command independently. The following settings use random initialization and the full command range for Omni.

```bash
python -m locolab.entrypoints.z_rl.train --task Velocity-Omni-WujiHand2 \
    --num_envs 3072 --physics newton_mjwarp --viz none --seed 89 --logger tensorboard

python -m locolab.entrypoints.z_rl.train --task Flip-WujiHand2 presets=forward \
    --num_envs 4096 --physics newton_mjwarp --viz none --seed 89 --logger tensorboard

python -m locolab.entrypoints.z_rl.train --task Flip-WujiHand2 presets=side \
    --num_envs 4096 --physics newton_mjwarp --viz none --seed 42 --logger tensorboard
```

| Training default | Omni | Forward and side rolls |
| --- | --- | --- |
| Last checkpoint | `model_5800.pt` | `model_3200.pt` |
| Steps per environment per PPO update | 24 | 24 |
| Adaptive learning rate, target KL | 0.025 | 0.02 |
| Discount γ / GAE λ | 0.99 / 0.95 | 1.0 / 0.97 |
| Initial Gaussian standard deviation | 0.28 | 0.30, bounded to [0.05, 0.35] |

The standard deviation controls exploration. The Gaussian mean can still exceed the action limits. Use the [evaluation protocol](evaluation.md#reproduce-a-measurement) to compare multiple seeds. The [gallery checkpoints](evaluation.md#checkpoint-provenance) came from separate runs.

### Training options

- **Omni.** After 48,000 control steps the default schedule increases the weights for yaw tracking, action magnitude and rate, slip, joint speed and body angular velocity. `presets=staged` replaces this schedule with a velocity curriculum. The ranges widen at 96,000 and 256,000 control steps. Set `--max_iterations 12001` to give the last stage about 32,000 steps. The default 5,801 updates cover only 139,224 steps per environment.
- **Rolls.** `forward` rotates about body +Y and `side` about +X. Append `beta` for Z-RL’s bounded Beta distribution or `alignment` to increase the existing orientation and joint limit costs after 48,000 steps. The two options are independent. Use `presets=side,beta,alignment` for both on a side roll.
- **Biped.** `presets=mr` selects the middle and ring fingers, their reset pose, sensors and drive scales. Use `env.rewards.clearance.params.height` for swing height and `env.curriculum.free_motion.params.steps` for the curl schedule. Play uses the final action scales.

### Play a trained policy

Keep `params/env.yaml` and `params/agent.yaml` with a new checkpoint. Set `CHECKPOINT` to the selected model’s path. This example plays the side roll trained above.

```bash
python -m locolab.entrypoints.z_rl.play --task Flip-WujiHand2 presets=side \
    --checkpoint "$CHECKPOINT" --physics newton_mjwarp --num_envs 1 --viz newton_gl --realtime
```

Omni’s command curricula share an experiment directory. Roll training options also share the directory for their axis. Select the file explicitly and match the actor distribution, especially for `beta`. To export the normalized actor, add `--export_onnx` and keep the controller configuration with `exported/policy.onnx`.

The [checkpoint hook](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/velocity/config/wuji_hand2/base_env_cfg.py) restores timing, stance, joint bounds, action scaling, filter settings, IMU delays and gait period from `params/env.yaml`. Explicit Hydra overrides take precedence. A standalone model falls back to task defaults. Those defaults cannot reproduce the saved controllers in the gallery.

### Replay the walking demo

The [comparison](media/omni-comparison.mp4) pairs seconds 3–23 of Jiang Xiangrui’s desk recording with one continuous simulated episode. The camera and [six commands](../logs/z_rl/wuji_hand2_omni/2026-12-28_demo/desk.csv) were chosen for visual similarity. The policy receives simulated observations and velocity targets. Hardware poses never enter the simulation.

```bash
run=logs/z_rl/wuji_hand2_omni/2026-12-28_demo
git lfs pull --include="$run/model_15.pt"
python scripts/tools/record_hand_rollout.py --task Velocity-Omni-WujiHand2 \
    --checkpoint "$run/model_15.pt" --course-file "$run/desk.csv" \
    --physics newton_mjwarp --viz none --num_envs 1 --seed 31415 --clean --output outputs/omni-desk
```

Keep the [saved controller settings](../logs/z_rl/wuji_hand2_omni/2026-12-28_demo/params/env.yaml) beside the weights. During motion the controller uses per-finger scales and a filter coefficient of 0.41226. During the two stops it replaces the actor output with a saved stance and uses a coefficient of 0.216. Use [course.csv](../logs/z_rl/wuji_hand2_omni/2026-12-28_demo/course.csv) for tracking tests.

## Demo commands

The five examples below use **one Omni checkpoint**. They change only the body-frame command. Linear speeds are in m/s and yaw rate is in rad/s.

| Motion | Recorder argument |
| --- | --- |
| Forward | `--twist 0.12 0 0` |
| Reverse | `--twist -0.09 0 0` |
| Sidestep | `--twist 0 0.08 0` |
| Turn in place | `--twist 0 0 0.42` |
| Follow an arc | `--twist 0.06 0 0.19` |

To check standing from a fixed start, use `--twist 0 0 0`. The `stood` check requires all five fingers to stay loaded after the first 0.5 s, planar drift within 3 cm and net rotation within 0.1 rad. For a stop after walking, use the [standard course](evaluation.md#contact-and-tracking).

| Reverse | Sidestep | Turn in place |
| :---: | :---: | :---: |
| ![Reverse](media/reverse.webp) | ![Sidestep](media/strafe.webp) | ![Turn](media/pivot.webp) |

The [middle and ring finger variant](media/middle-ring.webp) uses the same Biped task with `presets=mr`. Only the index–middle weights are bundled.

## Record a rollout

Set `CHECKPOINT` to a forward-roll model for the example below. The [recorder](../scripts/tools/record_hand_rollout.py) scores the first episode in each environment. It needs NumPy and SciPy. For video, install OpenCV and FFmpeg and select a MuJoCo rendering backend. For metrics only use `--no-video`. This example records a new forward roll at the evaluation physics rate.

```bash
python scripts/tools/record_hand_rollout.py --task Flip-WujiHand2 presets=forward \
    --checkpoint "$CHECKPOINT" --physics newton_mjwarp --viz none --num_envs 1 \
    --seed 31415 --clean --output outputs/forward \
    env.sim.dt=0.001 env.decimation=20 env.sim.render_interval=20
```

For another task, change the ID, preset and checkpoint together. Omit the three timing overrides outside Flip to use the checkpoint’s saved physics rate. Only Omni accepts `--twist`, `--course` (four random five-second commands) or `--course-file`. A course file must total 20 s. Use the header `duration_s,vx_m_s,vy_m_s,yaw_rad_s` with one constant command per row and positive durations divisible by the control period.

| Run | Start and output |
| --- | --- |
| `--num_envs 1` | Fixed reset. `--clean` hides the overlays. The video renders the recorded state and verifies fingertip positions. |
| `--num_envs 256 --no-video` | Randomized resets. `trials.json` contains every first episode. The saved trace shows the first passing trial, or trial one if all failed. |
| Add `--train_env_cfg` | Stress test with the training environment’s noise and randomization. The recorder still restores the saved controller. |

Each checkpoint gets a folder under `--output` named after the model stem. It contains `metrics.json`, `trace.npz` and, when requested, `rollout.mp4`. Checkpoints recorded together must have distinct file names and compatible settings. Use [batch scores](evaluation.md#reproduce-a-measurement) for comparisons.

## Controller and rewards

### Control timing

| Configuration | Physics steps per action | Actor IMU observation delay |
| --- | --- | --- |
| New Omni and Flip training | 4 × 5 ms | 20 ms |
| Omni evaluation | 4 × 5 ms | 20 ms |
| Flip evaluation | 20 × 1 ms | 20 ms |

Only projected gravity and angular velocity lag by one policy step. Joint feedback, commands and critic inputs stay current. The roll evaluation overrides the saved training step to update contacts and motor torque limits more frequently. Both settings retain 50 Hz control. Jump, Balance and Push have no added IMU delay.

### Joint targets

New Omni and Flip policies produce 20 actions in SDK joint order every 20 ms. Both tasks use the [same action](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/velocity/mdp/actions/stance_actions.py). For each joint, let `q0` be its asset stance angle and `s` be 0.5 rad for Omni or 1 rad for rolls.

```text
target = clamp(q0 + s * clamp(action, -1, 1), soft_min, soft_max)
filtered = previous + 0.5 * (target - previous)
```

The soft bounds span the middle 90% of each joint's range. The filter starts at the measured reset angle and halves the remaining error in one control step for a constant target. The LocoLab action subtracts encoder bias before writing to the PD drives. The hand model updates torque limits at each physics step. Stops and landings follow the same equations as motion. The controller reads neither velocity commands nor the episode clock. The policy can observe the command (Omni) or phase (rolls).

### What the rewards measure

[Velocity](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/velocity/config/wuji_hand2) and [agility](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/agility/config/wuji_hand2) register each environment and Z-RL runner. The task-specific terms complement LocoLab’s velocity, contact and joint penalties.

- **Omni and Push** share [the walking objective](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/velocity/config/wuji_hand2/mdp_cfg/rewards_cfg.py). The native velocity tracker uses the mount’s center of mass. Evaluation measures the mount origin, which can move differently during turns. Five-finger support requires two consecutive loaded frames. During motion each digit’s score saturates at 35% filtered duty. Omni averages the mean score and the weakest digit’s score. At rest the shared term requires simultaneous support. Omni also uses LocoLab’s `feet_standing_contact`.
- **Ground rolls** share [nine terms](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/agility/config/wuji_hand2/mdp_cfg/rewards_cfg.py). Only the gravity reference and signed turn progress depend on the axis. The reference completes one rotation between 0.5 and 1.5 s. From 1.8 s the reward favors fingertip support and low spin. [Landing](evaluation.md#check-a-ground-roll) is scored independently.
- **Biped** tracks the commanded speed and gait phase on the selected pair. The curl curriculum reduces the motion range of the other three digits.
- **Jump** rewards takeoff speed, airborne motion, clearance and landing. **Balance** tracks a periodic height, tilt or index-tip target. **Recovery** rewards upright support after a side fall. **Push** adds approach and cube speed along world +X, caps forward credit at 0.14 m/s and charges backward motion in full.

[RollProgress](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/agility/mdp/rewards.py) measures rotation using both unwrapped gravity and body-axis increments. At 0.5 s it discards positive head starts and preserves reverse motion. For angles `g` and `b` in turns, credit is `max(0, 1 − max(|1 − g|, |1 − b|))`, capped by the reference turn fraction. An ill-defined gravity projection invalidates progress until reset. After 1.8 s credit can only decrease.

The term pays the change in credit in radians per second. Isaac Lab multiplies by the control interval. With a finite three-second horizon and γ = 1, the increments sum to final credit before weighting. Reversals and extra turns therefore cancel earlier gains.

## Assets

The [Hand2 models](../source/wuji_hand_locolab/wuji_hand_locolab/assets/robots/wuji/Hand2) share one set of meshes in `meshes/right/`. Select the model through the task ID.

| Task | Source MJCF | Mount and drives |
| --- | --- | --- |
| Five-finger walking, jumping, balance, cube pushing, rolls and recovery | `xml/right_free.xml` | Free mount, WH120 drives |
| Upright walking | `xml/right_floating.xml` | Free mount, native Hand2 drives |
| Cube reorientation | `xml/right_reorient.xml` | Fixed mount, native Hand2 drives |

On first use, LocoLab's [assetx exporter](https://github.com/syw-robotics/LocoLab/blob/dev-lab3.0/source/locolab/locolab/utils/urdf/README.md) converts the selected MJCF to USD. It needs a writable asset directory and `uv` on `PATH`. The first run may download converter dependencies. Warm the cache once before launching parallel runs in the same checkout.

Simulation loads the USD from the generated bundle. Fingertip sensors and the rollout viewer read the matching `model.xml` through `robot_mjcf_path`. Edit the source MJCF and meshes and leave the generated `.locolab_usd_cache/` directory out of version control.

Run `python -m pytest -q tests` in the installed environment to check task registration, assets, observation and action conventions, and rollout scoring.

### Mount and IMU frames

The WH120 policies observe gravity and angular velocity in the `r_mount` frame of `right_free.xml`. Its axes differ from those of the native Hand2 mount by about 96.21°. The two frames share an origin. The native `right.xml` defines `r_wrist_imu_frame` relative to `r_wrist`. The WH120 model omits that marker. For hardware deployment, express the IMU measurements in the selected policy's mount frame and verify the transform against the physical sensor.

## Attribution

Hand locomotion and ground rolls adapt [MIT-licensed code](../source/wuji_hand_locolab/licenses/wuji-isaaclab-exp/LICENSE) from wuji-isaaclab-exp. The two-finger poses and timing draw on [Project SuperDex](../source/wuji_hand_locolab/licenses/project-superdex/ADAPTATION) under [Apache-2.0](../source/wuji_hand_locolab/licenses/project-superdex/LICENSE). See the [notice](../source/wuji_hand_locolab/licenses/project-superdex/NOTICE).
