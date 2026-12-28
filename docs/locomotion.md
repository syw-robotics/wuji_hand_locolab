# Wuji Hand 2 locomotion

[Install the extension](../README.md#installation) · [Choose a task](#task-catalog) · [Train and play](#train-and-play) · [Record a rollout](#record-a-rollout) · [Measure contact](#contact-and-tracking)

## Task catalog

See the [simulation gallery](../README.md#simulation-gallery) and [checkpoint evaluations](evaluation.md) for the policies behind the clips.

Each task has one training ID and a matching LocoLab `-Play` environment. Pass the same `presets=` choice to training, playback and recording. The first choice in each row is the default.

| Training ID | Objective | Presets |
| --- | --- | --- |
| `Velocity-Omni-WujiHand2` | Track body-frame velocity on five fingertips | Full range by default, `staged` for a three-stage curriculum |
| `Velocity-Biped-WujiHand2` | Alternate two supporting fingers with the other three curled | `im` for index and middle, `mr` for middle and ring |
| `Jump-WujiHand2` | Push off the floor and land on the fingertips | Vertical by default, `long` for forward travel, `turn` for rotation |
| `Balance-WujiHand2` | Maintain support through two cycles of height, tilt or finger motion | Dips by default, `sway` for lateral tilt, `wave` for lifting the index finger |
| `Push-Cube-WujiHand2` | Walk up to a free cube and push it along the ground | — |
| `Flip-WujiHand2` | Roll over the palm and regain fingertip support | `forward` or `side` |
| `Recovery-Side-WujiHand2` | Stand up from a side fall | — |

The finger pairs, jump targets, balance targets and roll axes use separate policies. The presets select their checkpoint directories. Adjust swing height with `env.rewards.clearance.params.height` and the curl schedule with `env.curriculum.free_motion.params.steps`.

## Demo commands

The five examples below use **one Omni checkpoint**. They change only the body-frame command. Linear speeds are in m/s and yaw rate is in rad/s.

| Motion | Recorder argument |
| --- | --- |
| Forward | `--twist 0.12 0 0` |
| Reverse | `--twist -0.09 0 0` |
| Sidestep | `--twist 0 0.08 0` |
| Turn in place | `--twist 0 0 0.42` |
| Follow an arc | `--twist 0.06 0 0.19` |

To check standing from a fixed start, use `--twist 0 0 0`. The `stood` check requires all five fingers to stay loaded after the first 0.5 s, planar drift within 3 cm and net rotation within 0.1 rad. For a stop after walking, use the [comparison course](#replay-the-walking-demo). The bundled controller has a dedicated standing target.

| Reverse | Sidestep | Turn in place |
| :---: | :---: | :---: |
| ![Reverse](media/reverse.webp) | ![Sidestep](media/strafe.webp) | ![Turn](media/pivot.webp) |

The [middle and ring finger variant](media/middle-ring.webp) uses the same Biped task with `presets=mr`. Only the index–middle weights are bundled.

## Train and play

Run both commands from the repository root. This example selects the middle and ring fingers together with their reset pose, contact sensors and drive scales.

```bash
task=Velocity-Biped-WujiHand2
python -m locolab.entrypoints.z_rl.train --task "$task" presets=mr --physics newton_mjwarp --num_envs 4096
python -m locolab.entrypoints.z_rl.play --task "$task" presets=mr --physics newton_mjwarp --num_envs 1 --viz newton_gl --realtime
```

To play a specific checkpoint, pass `--checkpoint /path/to/model.pt`. The [walking checkpoint](#replay-the-walking-demo) is stored in Git LFS.

Keep the run's `params/env.yaml` beside the checkpoint. Both LocoLab’s play command and the rollout tool load the actor and iteration through Z-RL. LocoLab's `restore_checkpoint` hook restores the joint pose, soft joint limits, per-joint target bounds, action scales and offsets, filters, motor speed limits, standing and landing settings, IMU delays and gait period. Play keeps its own reset events, commands and noise settings. Explicit Hydra overrides take precedence. If the file is missing, supply the missing settings explicitly. The recorder warns and writes a null `env_yaml_sha256` in that case. The rollout tool restores the same saved playback fields for `--train_env_cfg` while keeping the training environment’s noise and dynamics randomization.

Add `--export_onnx` to the play command to write the normalized actor to `exported/policy.onnx` beside the checkpoint. For locomotion, keep the control settings with the actor. Cube reorientation has its own wuji-mjlab deployment format.

### Replay the walking demo

The [comparison](media/omni-comparison.mp4) uses seconds 3–23 of Jiang Xiangrui’s desk video and one continuous simulated episode. We chose the [body-frame commands](../logs/z_rl/wuji_hand2_omni/2026-12-28_demo/desk.csv) and camera angle for visual similarity. The simulation receives only velocity targets and simulated sensor readings. No hardware poses enter the controller or renderer. Both clips run at their recorded speed.

From the repository root, fetch the weights. The interactive viewer samples random commands. Use the recording command below for the desk sequence.

```bash
run=logs/z_rl/wuji_hand2_omni/2026-12-28_demo
git lfs pull --include="$run/model_15.pt"
python -m locolab.entrypoints.z_rl.play --task Velocity-Omni-WujiHand2 --checkpoint "$run/model_15.pt" \
    --physics newton_mjwarp --num_envs 1 --viz newton_gl --realtime
```

To repeat the 20-second sequence with the standard camera, use the [rollout tool](#record-a-rollout). Add `--no-video` for metrics only.

```bash
python scripts/tools/record_hand_rollout.py --task Velocity-Omni-WujiHand2 \
    --checkpoint "$run/model_15.pt" --course-file "$run/desk.csv" \
    --physics newton_mjwarp --viz none --num_envs 1 --seed 31415 --clean --output outputs/omni-comparison
```

Keep [`params/env.yaml`](../logs/z_rl/wuji_hand2_omni/2026-12-28_demo/params/env.yaml) beside the weights. It contains joint offsets, per-finger scales and action smoothing calibrated in simulation. The controller filters moving targets with coefficient 0.41226. At zero command it discards the actor output and filters the saved standing target with coefficient 0.216. This covers 4 of the 20 seconds in the video. Projected gravity and angular velocity lag by one control step.

Use [course.csv](../logs/z_rl/wuji_hand2_omni/2026-12-28_demo/course.csv) for the standard tracking test. It includes straight travel, reversal, strafing, combined travel and yaw, turning in place and two scored stops. The [results](evaluation.md#walking-and-stopping) distinguish this test from the desk demo.

### Control timing

By default, four 5 ms physics steps make up one 20 ms policy action. The five-finger velocity policy reads 69 values and produces 20 joint commands in SDK order.

To reproduce the inertial delay used in the Omni comparison, append these four Hydra overrides to the training command. Include them at playback when using a standalone checkpoint. They delay projected gravity and angular velocity by one control step. Joint feedback and velocity commands stay current.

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

Playback restores the physics step and decimation from `params/env.yaml`. Keep their product at 20 ms when testing smaller steps. A large position command can accelerate a joint through its no-load speed before the next torque update. A smaller step reduces this overshoot.

## Record a rollout

The [rollout tool](../scripts/tools/record_hand_rollout.py) uses the registered play environment by default. Scoring requires NumPy and SciPy. Install OpenCV and FFmpeg and select a MuJoCo rendering backend for video, or use `--no-video` for metrics only. Set `CHECKPOINT` to a trained `Velocity-Omni-WujiHand2` checkpoint.

```bash
task=Velocity-Omni-WujiHand2
python scripts/tools/record_hand_rollout.py --task "$task" --checkpoint "$CHECKPOINT" \
    --physics newton_mjwarp --viz none --course --seed 24 --output outputs/omni
```

A single trial uses a fixed reset. The tool writes `rollout.mp4`, `trace.npz` and `metrics.json` under the output directory in a folder named after the checkpoint. The video replays recorded poses and checks fingertip locations against the simulation.

For a batch, add `--num_envs 256 --no-video` (`--trials` is an alias for `--num_envs`). Checkpoints recorded together share one simulation and must use matching control settings. The tool retains randomized resets and writes every trial's scores to `trials.json`. The saved trace represents the first passing trial or the first trial if none pass.

For Omni, choose a [fixed twist](#demo-commands), `--course` for four random five-second commands or `--course-file path/to/course.csv` for a shared 20-second sequence. Seed 24 includes a stop in the second interval of a single random trial. Omit command flags for the other tasks. Add `--clean` for a video without overlays.

Use the CSV header `duration_s,vx_m_s,vy_m_s,yaw_rad_s` and one row per constant body-frame command. Each duration must be a positive multiple of the control period. The file supplies velocity targets only. The policy reads simulated observations. An enabled standing controller replaces the policy target whenever the command is zero.

### Check a jump or a cube push

The jump policy observes the episode clock. The recorder checks floor contact on all 22 links at each physics step. After the initial 0.25 s, the longest interval with a summed load below 0.05 N must last at least 80 ms. Before takeoff, at least two tips must carry over 0.2 N each for a cumulative 0.2 s. In flight the center of mass must rise at least 8 mm and descend at least 3 mm, with all five tip markers simultaneously at least 12 mm above the ground at some point. Marker height supplements the contact check because a marker can sit above the floor while its pad touches it.

The landing must leave at least 0.7 s of recorded motion. Throughout the last 0.5 s at least two tips must carry over 0.2 N each, mount height must reach 90 mm, upright cosine must exceed 0.92 and mean angular speed must stay below 1.5 rad/s. Any measured palm contact fails the jump.

`air_forward_m` and `air_yaw_deg` measure motion **only in flight**. A forward jump needs 5 cm of travel and a turning jump needs 30° of rotation. Other jump presets must stay below the corresponding absolute thresholds. Lateral travel must stay below 5 cm.

The push policy observes the cube position relative to the mount. The 54 mm, 120 g cube is a free rigid body. A pass requires at least 20 cm of forward cube motion, at most 10 cm of lateral drift and an upright finish without palm contact. Both checks reject joint position limit excursions. They do not certify motor speed or hardware safety.

The push exercise draws on [Fingers as Legs](https://srl-ethz.github.io/website-fingers-as-legs/). This implementation uses the simulator's object pose and the existing reorientation cube.

### Check a balance motion

Each target has two one-second cycles between 0.5 and 2.5 s. Score the full three seconds, including entry and exit. Both cycles must reach the minimum range and net horizontal displacement must stay within 10 cm. At least three fingertips need more than 0.05 N each in at least 80% of frames. Reject early falls, any measured palm contact or joint excursion and a poor finish (mean upright cosine ≤ 0.92 or mean spin ≥ 1.5 rad/s over the final 0.5 s).

| Motion | Tracked signal | Target range | Minimum span per cycle | Maximum RMSE |
| --- | --- | --- | --- | --- |
| Dips | Mount height | 75–140 mm | 35 mm | 18 mm |
| Sway | Lateral component of unit gravity in the mount frame | −0.5 to 0.5 | 0.6 | 0.18 |
| Wave | Index tip marker height | 6–91 mm | 50 mm | 25 mm |

### Check a ground roll

Set `CHECKPOINT` to a forward-roll policy, or use `presets=side` with a side-roll policy. Keep the corresponding `params/env.yaml` beside the checkpoint. The [roll actors](evaluation.md#checkpoint-provenance) were refined in simulation. The playback settings include the 1 ms physics step and 20 ms IMU delay described above. The soft range changes both the normalized observations and the targets. Optional `actions.joint_pos.clip` bounds in radians further restrict targets before smoothing.

```bash
python scripts/tools/record_hand_rollout.py --task Flip-WujiHand2 --checkpoint "$CHECKPOINT" \
    --physics newton_mjwarp --viz none --seed 25319 --num_envs 1024 --no-video --output outputs/roll
```

For a stress test, add `--train_env_cfg` to the recording command and use a separate output folder. This selects the registered training environment while retaining the saved control settings and running inference only. The roll tasks randomize contact, drives, masses and sensor readings. Start a new process with a different seed for another draw of the physical parameters. Changing the reset seed inside an existing simulation leaves startup parameters unchanged.

To isolate the contribution of motor strength, repeat the stress test with the same seed and batch size and pass `env.events.robot_effort_limits.params.scale_range=[1.0,1.0]`. This keeps the nominal torque limits and the torque-speed curve. Compare the full batches, since the video shows only the selected trial.

Inspect `trials.json` for the whole batch. A roll passes `landed` only if it completes one turn over the palm, settles on the fingertips and stays within the model's joint position limits. The turn must be within 0.09 rotations by gravity and within 0.24 rotations by integrated motion around the requested body axis. The recorder checks palm contact at the control rate from 0.5 to 1.5 s. Older traces without limit measurements cannot pass this check.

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

Omni and Push share 11 LocoLab terms and one support term. The support term rewards repeated contact on each digit in motion and simultaneous support at rest. Its default weight is 5.4. Set `env.rewards.five_finger_support.weight=0` to disable it. The separate standing controller is active only when `env.actions.joint_pos.stand_alpha` is positive. The bundled Omni checkpoint enables it. Fresh training defaults to policy control throughout.

The recorder reports both full-episode error and `moving_planar_mae_m_s` / `moving_yaw_mae_rad_s` for frames with a nonzero command, including starts and pure turns. All three command magnitudes must be at most 1e−5 for a frame to count as standing. The moving errors and `moving_action_clip_fraction` are null if no movement was requested. The projected error `command_axis_mae_m_s` only includes translation commands and is null for a pure turn or a stationary trial.

## Implementation

[Velocity configurations](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/velocity/config/wuji_hand2) and [agility configurations](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/agility/config/wuji_hand2) bind each environment to its Z-RL runner. Staged Omni training uses LocoLab's curriculum checkpoint support to restore the command ranges and control step. Biped runs restore the duration and step of the transition to smaller action ranges on the three free fingers. For a new training stage, set `env.curriculum.free_motion.resume=false` to start a fresh transition. Play uses the final scales.

## Assets

The [Hand2 models](../source/wuji_hand_locolab/wuji_hand_locolab/assets/robots/wuji/Hand2) share one set of meshes in `meshes/right/`. Select the model through the task ID.

| Task | Source MJCF | Mount and drives |
| --- | --- | --- |
| Five-finger walking, jumping, balance, cube pushing, rolls and recovery | `xml/right_free.xml` | Free mount, WH120 drives |
| Upright walking | `xml/right_floating.xml` | Free mount, native Hand2 drives |
| Cube reorientation | `xml/right_reorient.xml` | Fixed mount, native Hand2 drives |

On first use, LocoLab's [assetx exporter](https://github.com/syw-robotics/LocoLab/blob/dev-lab3.0/source/locolab/locolab/utils/urdf/README.md) converts the selected MJCF to USD. It needs a writable asset directory and `uv` on `PATH`. The first run may download converter dependencies. Processes sharing an asset directory take a per-model file lock while LocoLab checks or builds the bundle.

Simulation loads the USD from the generated bundle. Fingertip sensors and the rollout viewer read the matching `model.xml` through `robot_mjcf_path`. Edit the source MJCF and meshes and leave the generated `.locolab_usd_cache/` directory out of version control.

Run `python -m pytest -q tests` in the installed environment to check task registration, assets, observation and action conventions, and rollout scoring.

### Mount and IMU frames

The WH120 policies observe gravity and angular velocity in the `r_mount` frame of `right_free.xml`. Its axes differ from those of the native Hand2 mount by about 96.21°. The two frames share an origin. The native `right.xml` defines `r_wrist_imu_frame` relative to `r_wrist`. The WH120 model omits that marker. For hardware deployment, express the IMU measurements in the selected policy's mount frame and verify the transform against the physical sensor.

## Attribution

Hand locomotion and ground rolls adapt [MIT-licensed code](../source/wuji_hand_locolab/licenses/wuji-isaaclab-exp/LICENSE) from wuji-isaaclab-exp. The two-finger poses and timing draw on [Project SuperDex](../source/wuji_hand_locolab/licenses/project-superdex/ADAPTATION) under [Apache-2.0](../source/wuji_hand_locolab/licenses/project-superdex/LICENSE). See the [notice](../source/wuji_hand_locolab/licenses/project-superdex/NOTICE).
