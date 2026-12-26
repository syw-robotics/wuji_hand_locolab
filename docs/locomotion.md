# Wuji Hand 2 locomotion

[Install the extension](../README.md#installation) · [Choose a task](#task-catalog) · [Train and play](#train-and-play) · [Record a rollout](#record-a-rollout) · [Measure contact](#contact-and-tracking)

| Reverse walking | Lateral walking | Recovery from a side fall |
| :---: | :---: | :---: |
| ![Hand walking backward](media/reverse.webp) | ![Hand stepping sideways](media/strafe.webp) | ![Hand returning to fingertip support from its side](media/recovery.webp) |

The [simulation gallery](../README.md#simulation-gallery) shows OmniSmooth, Pivot, both High-Curl gaits and both ground rolls. Walking policies follow velocity commands. The roll and recovery policies start from a task-specific pose.

## Task catalog

Pass one of the following IDs to the Z-RL scripts. LocoLab registers a matching `-Play` environment for each task and selects it during playback.

### Five-finger walking

| Task ID | Motion |
| --- | --- |
| `Velocity-Flat-WujiHand2` | Expand the command range in three curriculum stages |
| `Velocity-Forward-WujiHand2` | Walk forward at a target of 0.12 m/s |
| `Velocity-Backward-WujiHand2` | Walk backward at 0.09 m/s |
| `Velocity-Strafe-WujiHand2` | Move laterally at 0.08 m/s |
| `Velocity-Pivot-WujiHand2` | Turn in place at 0.42 rad/s |
| `Velocity-Arc-WujiHand2` | Combine 0.10 m/s forward motion with 0.38 rad/s yaw |
| `Velocity-Smooth-WujiHand2` | Walk forward with stronger action smoothing |
| `Velocity-FiveFinger-WujiHand2` | Repeatedly load and release each fingertip |
| `Velocity-Omni-WujiHand2` | Follow changing planar, yaw and stop commands |
| `Velocity-OmniSmooth-WujiHand2` | Follow the same command range with smoother motion |

### Upright two-finger walking

IM uses the index and middle fingers. MR uses the middle and ring fingers. High steps increase swing clearance. Curl variants reduce the motion of the three unused fingers. Select the pair and curl mode through the task ID so the reset pose, contact sensors and action scales agree.

| Gait | Index and middle | Middle and ring |
| --- | --- | --- |
| Standard | `Velocity-Biped-IM-WujiHand2` | `Velocity-Biped-MR-WujiHand2` |
| High step | `Velocity-Biped-IM-High-WujiHand2` | `Velocity-Biped-MR-High-WujiHand2` |
| Curled | `Velocity-Biped-IM-Curl-WujiHand2` | `Velocity-Biped-MR-Curl-WujiHand2` |
| High step, curled | `Velocity-Biped-IM-High-Curl-WujiHand2` | `Velocity-Biped-MR-High-Curl-WujiHand2` |

### Ground rolls and recovery

| Task ID | Motion |
| --- | --- |
| `Flip-Forward-WujiHand2` | Roll forward through one turn and settle on the fingertips |
| `Flip-Side-WujiHand2` | Roll sideways through one turn and settle on the fingertips |
| `Recovery-Side-WujiHand2` | Return to fingertip support from a side fall |

## Train and play

Run both commands from the repository root. The example trains an upright two-finger gait and plays its latest checkpoint.

```bash
task=Velocity-Biped-IM-High-Curl-WujiHand2
python scripts/z_rl/train.py --task "$task" --physics newton_mjwarp --num_envs 4096
python scripts/z_rl/play.py --task "$task" --physics newton_mjwarp --num_envs 1 --viz newton_gl --realtime
```

Each task has a separate Z-RL experiment directory. To play a specific checkpoint, pass `--checkpoint /path/to/model.pt`. Use the task ID from training. The two [OmniSmooth checkpoints](#replay-the-omnismooth-comparison) are included through Git LFS.

Keep the run's `params/env.yaml` beside the checkpoint. Both `play.py` and the rollout tool load the actor and iteration through Z-RL. LocoLab's `restore_checkpoint` hook restores the joint pose, soft joint limits, per-joint target bounds, action scales and offsets, filters, motor speed limits, standing and landing settings, IMU delays and gait period. Play keeps its own reset events, commands and noise settings. Explicit Hydra overrides take precedence. Supply the training overrides yourself when the file is missing or when using `play.py --train_env_cfg`.

Add `--export_onnx` to the play command to write the normalized actor to `exported/policy.onnx` beside the checkpoint. For locomotion, keep the control settings with the actor. The cube task has its own wuji-mjlab deployment format.

### Replay the OmniSmooth comparison

The [comparison video](media/omni-comparison.mp4) shows hardware footage from Jiang Xiangrui's desk recording and the Wuji Spider carpet demo on the left. The center shows [model 3700](../logs/z_rl/wuji_hand2_omni_smooth/2026-12-25_21-01-15_newton_mjwarp_track/model_3700.pt). The right shows [Track 4000](../logs/z_rl/wuji_hand2_omni_smooth/2026-12-25_21-01-15_newton_mjwarp_track/model_4000.pt), fine-tuned from 3700 with revised tracking, support and action penalties. Each 20-second chapter shows the same two simulation runs from a different camera angle.

From the repository root, fetch both checkpoints and play the original policy. Substitute `model_4000.pt` to try Track.

```bash
run=logs/z_rl/wuji_hand2_omni_smooth/2026-12-25_21-01-15_newton_mjwarp_track
git lfs pull --include="$run/*.pt"
python scripts/z_rl/play.py --task Velocity-OmniSmooth-WujiHand2 --checkpoint "$run/model_3700.pt" \
    --physics newton_mjwarp --num_envs 1 --viz newton_gl --realtime
```

For the exact command sequence, keep the same `run` variable and use the [rollout tool](#record-a-rollout). It runs both policies and writes a separate trace, score and standard viewer video for each. Add `--no-video` to skip rendering.

```bash
python scripts/tools/record_hand_rollout.py --task Velocity-OmniSmooth-WujiHand2 \
    --checkpoint "$run/model_3700.pt" "$run/model_4000.pt" --course-file "$run/course.csv" \
    --physics newton_mjwarp --viz none --seed 31415 --output outputs/omni-comparison
```

The shared [playback settings](../logs/z_rl/wuji_hand2_omni_smooth/2026-12-25_21-01-15_newton_mjwarp_track/params/env.yaml) include joint offsets, per-finger scales and action smoothing calibrated in simulation. In particular, the original policy trained with a smoothing coefficient of 0.404235 and runs here with 0.424523. Both policies control the hand during stops (`stand_alpha: 0`). Projected gravity and angular velocity lag by one 20 ms control step. Keep the settings next to the weights when copying them.

The [command sequence](../logs/z_rl/wuji_hand2_omni_smooth/2026-12-25_21-01-15_newton_mjwarp_track/course.csv) was fixed before recording. Neither simulation used a trajectory from the hardware footage. Physics can vary slightly across runs. During the in-place turn at 15–18 seconds, the recorded policies averaged −0.182 rad/s (3700) and −0.064 rad/s (Track) against a target of −0.30 rad/s. The hardware clips have no matching command logs or confirmed checkpoint IDs.

### Control timing

By default, four 5 ms physics steps make up one 20 ms policy action. The five-finger velocity policy reads 69 values and produces 20 joint commands in SDK order.

To reproduce the inertial delay used in the five-finger previews, append these four Hydra overrides to the training command. Include them at playback when using a standalone checkpoint. They delay projected gravity and angular velocity by one control step. Joint feedback and velocity commands stay current.

```bash
env.observations.policy.projected_gravity.delay_min_lag=1 \
env.observations.policy.projected_gravity.delay_max_lag=1 \
env.observations.policy.base_ang_vel.delay_min_lag=1 \
env.observations.policy.base_ang_vel.delay_max_lag=1
```

For ground rolls, append these overrides to the training command to update the motor torque limits every millisecond while keeping the same 50 Hz policy. Use the four observation overrides above as well to train with 20 ms of IMU delay.

```bash
env.sim.dt=0.001 env.decimation=20 env.sim.render_interval=20
```

Roll playback restores the physics step and decimation from `params/env.yaml`. Keep their product at 20 ms when testing smaller steps. A large position command can accelerate a joint through its no-load speed before the next torque update. A smaller step reduces this overshoot.

## Record a rollout

The [rollout tool](../scripts/tools/record_hand_rollout.py) uses the registered play environment by default. Scoring requires NumPy and SciPy. Install OpenCV and FFmpeg and select a MuJoCo rendering backend for video, or use `--no-video` for metrics only. Set `CHECKPOINT` to a trained OmniSmooth checkpoint.

```bash
task=Velocity-OmniSmooth-WujiHand2
python scripts/tools/record_hand_rollout.py --task "$task" --checkpoint "$CHECKPOINT" \
    --physics newton_mjwarp --viz none --course --seed 24 --output outputs/omni
```

A single trial uses a fixed reset. The tool writes `rollout.mp4`, `trace.npz` and `metrics.json` under the output directory in a folder named after the checkpoint. The video replays recorded poses and checks fingertip locations against the simulation.

For a batch, add `--num_envs 256 --no-video` (`--trials` is an alias for `--num_envs`). Checkpoints recorded together share one simulation and must use matching control settings. The tool retains randomized resets and writes every trial's scores to `trials.json`. The saved trace represents the first passing trial or the first trial if none pass.

Use `--course` with Flat, Omni or OmniSmooth for four consecutive five-second commands. In a single trial, seed 24 sets the second command to zero. Alternatively, use `--speed 0.12` for a fixed forward speed or `--course-file path/to/course.csv` for a shared 20-second sequence. Omit these flags for other tasks.

Use the CSV header `duration_s,vx_m_s,vy_m_s,yaw_rad_s` and one row per constant body-frame command. Each duration must be a positive multiple of the control period. The file supplies velocity targets only. The policy still computes every action from the simulated observations.

### Check a ground roll

Set `CHECKPOINT` to a forward-roll policy, or use `Flip-Side-WujiHand2` with a side-roll policy. Keep the corresponding `params/env.yaml` beside the checkpoint. The gallery uses Z-RL actors refined through distillation and population search in simulation. The playback settings include the 1 ms physics step and 20 ms IMU delay described above. The soft range changes both the normalized observations and the targets. Optional `actions.joint_pos.clip` bounds in radians further restrict targets before smoothing.

```bash
python scripts/tools/record_hand_rollout.py --task Flip-Forward-WujiHand2 --checkpoint "$CHECKPOINT" \
    --physics newton_mjwarp --viz none --seed 25319 --num_envs 1024 --no-video --output outputs/roll
```

For a stress test, add `--train_env_cfg` to the recording command and use a separate output folder. This selects the registered training environment while retaining the saved control settings and running inference only. The roll tasks randomize contact, drives, masses and sensor readings. Start a new process with a different seed for another draw of the physical parameters. Changing the reset seed inside an existing simulation leaves startup parameters unchanged.

To isolate the contribution of motor strength, repeat the stress test with the same seed and batch size and pass `env.events.robot_effort_limits.params.scale_range=[1.0,1.0]`. This keeps the nominal torque limits and the torque-speed curve. Compare the full batches, since the video shows only the selected trial.

Inspect `trials.json` for the whole batch. A roll passes `landed` only if it completes one turn over the palm, settles on the fingertips and stays within the model's joint position limits. Older traces without limit measurements cannot pass this check.

- `min_joint_margin_deg` is the smallest distance to either joint limit across all 20 joints. The recorder checks the initial pose and every physics step, including the step before reset. A negative value means the joint crossed a limit.
- `joint_limit_steps` counts 20 ms control intervals with at least one excursion. `first_joint_limit_step` gives the first affected interval or null. `min_margin_joint` and `min_margin_step` identify the joint and interval with the smallest margin, which can occur later. Steps and SDK joint indices start at zero. The per-joint minima are stored in `trace.npz` as `joint_margin` in radians.
- `action_clip_fraction` measures the fraction of policy outputs outside [−1, 1] before target scaling. `action_near_limit_fraction` includes every output with an absolute value of at least 0.95. Both count individual joint commands before smoothing and target bounds.
- `peak_speed_ratio` compares the fastest measured motion of each joint with its motor's no-load speed and reports the largest ratio. The drive loses torque in the direction of motion at that speed but can still brake. Contact and coupled motion can drive a joint faster.
- `above_no_load_fraction` counts joint samples above their respective no-load speeds divided by all joint samples at the ends of physics steps. Inspect both the peak and the duration before considering a hardware test. The `landed` check does not enforce a velocity limit.

## Contact and tracking

In `metrics.json`, check `planar_mae_m_s` and `yaw_mae_rad_s` for tracking error. For five-finger walking, `five_finger_contact` reports ground support for the thumb, index, middle, ring and little finger, in that order. The [offline metrics](../source/wuji_hand_locolab/wuji_hand_locolab/utils/locomotion/metrics.py) score the saved trace.

- **Walking** — Skip the first 0.5 s. Each digit must exceed 0.2 N in at least 10% of moving frames and contribute at least 2.5% of total fingertip load. Unloaded intervals may last up to 0.50 s. Read `moving_duty`, `load_share` and `max_gap_s` for these three measures. A single-frame impulse does not interrupt a long swing.
- **Stopping** — Score stops of at least 1 s following motion. Allow 0.5 s to settle after the command reaches zero. All five digits must exceed 0.2 N in every scored frame. The target is `stopped_all = 1.0`. A null value means there was no qualifying stop. Use `stopped_duty` to identify individual fingers that lifted.
- **Upright walking** — Check alternating steps on the designated pair, contact on other links and motion of the three unused fingers.

The five-finger support reward is opt-in through `env.rewards.five_finger_support.weight`. A nonzero `env.actions.joint_pos.stand_alpha` enables a separate standing target.

## Implementation

[Velocity configurations](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/velocity/config/wuji_hand2) and [roll and recovery configurations](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/flip/config/wuji_hand2) bind each environment to its Z-RL runner. Flat walking uses LocoLab's curriculum checkpoint support to restore the command ranges and control step. Curl tasks restore the duration and step of the transition to smaller action ranges on the three free fingers. For a new training stage, set `env.curriculum.free_motion.resume=false` to start a fresh transition. Play uses the final scales.

## Assets

The [Hand2 models](../source/wuji_hand_locolab/wuji_hand_locolab/assets/robots/wuji/Hand2) share one set of meshes in `meshes/right/`. Select the model through the task ID.

| Task | Source MJCF | Mount and drives |
| --- | --- | --- |
| Five-finger walking, rolls and recovery | `xml/right_free.xml` | Free mount, WH120 drives |
| Upright walking | `xml/right_floating.xml` | Free mount, native Hand2 drives |
| Cube reorientation | `xml/right_reorient.xml` | Fixed mount, native Hand2 drives |

On first use, LocoLab's [assetx exporter](https://github.com/syw-robotics/LocoLab/blob/dev-lab3.0/source/locolab/locolab/utils/urdf/README.md) converts the selected MJCF to USD. It needs a writable asset directory and `uv` on `PATH`. The first run may download converter dependencies. Processes sharing an asset directory take a per-model file lock while LocoLab checks or builds the bundle.

Simulation loads the USD from the generated bundle. Fingertip sensors and the rollout viewer read the matching `model.xml` through `robot_mjcf_path`. Edit the source MJCF and meshes and leave the generated `.locolab_usd_cache/` directory out of version control.

Run `python -m pytest -q tests` in the installed environment to check task registration, assets, observation and action conventions, and rollout scoring.

### Mount and IMU frames

The WH120 policies observe gravity and angular velocity in the `r_mount` frame of `right_free.xml`. Its axes differ from those of the native Hand2 mount by about 96.21°. The two frames share an origin. The native `right.xml` defines `r_wrist_imu_frame` relative to `r_wrist`. The WH120 model omits that marker. For hardware deployment, express the IMU measurements in the selected policy's mount frame and verify the transform against the physical sensor.

## Attribution

Hand locomotion and ground rolls adapt [MIT-licensed code](../source/wuji_hand_locolab/licenses/wuji-isaaclab-exp/LICENSE) from wuji-isaaclab-exp. The two-finger poses and timing draw on [Project SuperDex](../source/wuji_hand_locolab/licenses/project-superdex/ADAPTATION) under [Apache-2.0](../source/wuji_hand_locolab/licenses/project-superdex/LICENSE). See the [notice](../source/wuji_hand_locolab/licenses/project-superdex/NOTICE).
