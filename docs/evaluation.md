# Hand locomotion evaluation

[Train and play](locomotion.md#train-and-play) · [Run the evaluation](#reproduce-a-measurement) · [Motion checks](#contact-and-tracking) · [Gallery checkpoints](#policy-evaluation) · [Provenance](#checkpoint-provenance)

## Training from scratch

These runs use [the default Omni and Flip settings](locomotion.md#train-omni-and-the-ground-rolls-from-scratch) with random initialization. Each cell lists training seeds **42 / 89 / 123** in that order. Run each training command once per seed, changing only `--seed`. Each seed uses its own final checkpoint and 256 first episodes per condition. The gallery below uses different weights and controllers.

| Motion | Play successes / 256 | Stress successes / 256 | Play outputs outside ±1 |
| --- | --- | --- | --- |
| Forward roll | 241 / 0 / 0 | 223 / 0 / 0 | 31.27% / 25.50% / 18.43% |
| Side roll | 256 / 256 / 256 | 254 / 256 / 256 | 14.50% / 19.30% / 4.73% |

| Omni on the standard course | Play | Stress |
| --- | --- | --- |
| All five digits participated / 256 | 256 / 256 / 256 | 247 / 256 / 256 |
| All five loaded throughout both stops / 256 | 1 / 256 / 256 | 80 / 101 / 113 |
| Planar speed error (m/s) | 0.02063 / 0.01700 / 0.02053 | 0.02348 / 0.02030 / 0.02313 |
| Yaw rate error (rad/s) | 0.07831 / 0.06658 / 0.05329 | 0.09007 / 0.08120 / 0.07616 |

Forward rolls and continuous support at rest vary across seeds. For Omni seed 42, the median episode had all fingers down for 98% of the scored stop frames, but only one episode maintained support in every frame. The three training seeds measure run-to-run variation. Repeated resets measure how sensitive each trained policy is to its environment.

## Reproduce a measurement

Use the [installed project](../README.md#installation) and one fresh simulator process per condition. Set `CHECKPOINT` to a model with its adjacent `params/env.yaml`. Select the same actor distribution and motion preset used in training.

| Condition | Seed | Recorder options | Purpose |
| --- | --- | --- | --- |
| Play | 271828 | `--num_envs 256 --no-video` | Randomized resets in the play configuration |
| Stress | 161803 | `--num_envs 256 --no-video --train_env_cfg` | Retain the training environment’s noise and dynamics randomization |
| Video | 31415 | `--num_envs 1 --clean` | One fixed start, independent of the scored batches |

Use the final `model_5800.pt` for Omni and `model_3200.pt` for Flip. The standard route fixes all velocity commands. The resampling override matches the evaluation configuration. Use a different output directory for each seed, axis and condition.

```bash
course=logs/z_rl/wuji_hand2_omni/2026-12-28_demo/course.csv
python scripts/tools/record_hand_rollout.py --task Velocity-Omni-WujiHand2 \
    --checkpoint "$CHECKPOINT" --physics newton_mjwarp --viz none --course-file "$course" \
    --num_envs 256 --seed 271828 --no-video --output outputs/omni-play \
    'env.commands.twist.resampling_time_range=[3.0,8.0]'
```

For a forward roll, set `CHECKPOINT` to its model. For a side roll, also change the preset and output directory. Keep all three timing overrides in every roll evaluation, including recordings.

```bash
python scripts/tools/record_hand_rollout.py --task Flip-WujiHand2 presets=forward \
    --checkpoint "$CHECKPOINT" --physics newton_mjwarp --viz none \
    --num_envs 256 --seed 271828 --no-video --output outputs/forward-play \
    env.sim.dt=0.001 env.decimation=20 env.sim.render_interval=20
```

The training environment draws contact, drive and mass parameters at startup. Omni also receives random velocity disturbances every 4–7 s. Biped uses its own reset and observation settings without startup dynamics randomization or pushes. The recorder restores the checkpoint’s control settings in both conditions. See [training events](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/velocity/config/wuji_hand2/mdp_cfg/events_cfg.py).

### Matched comparisons

Read `trials.json` for **every first episode**, including early failures. Compute counts over the full batch and report the median of per-episode tracking errors, contact fractions and clipping fractions. `metrics.json` contains the selected trial’s measurements, batch counts, checkpoint and configuration hashes, timing and IMU lags. The selected trace can be a successful example even when most trials failed.

Compare `initial_state_sha256` and, for a course, `command_sha256` per episode. Also check the controller, step size and observation delay. Early termination shortens the recorded command sequence. Use `segments` for reverse, lateral and pivot errors and report the number of complete segments. Include transitions.

## Contact and tracking

For each trial, check `planar_mae_m_s` and `yaw_mae_rad_s` for tracking error. For five-finger walking, `five_finger_contact` reports ground support for the thumb, index, middle, ring and little finger, in that order. The [offline metrics](../source/wuji_hand_locolab/wuji_hand_locolab/utils/locomotion/metrics.py) score the saved trace.

- **Walking** — Skip the first 0.5 s. Each digit must exceed 0.2 N in at least 10% of moving frames and contribute at least 2.5% of total fingertip load. Unloaded intervals may last up to 0.50 s. Read `moving_duty`, `load_share` and `max_gap_s` for these three measures. A single-frame impulse does not interrupt a long swing.
- **Stopping** — Score stops of at least 1 s following motion. Allow 0.5 s to settle after the command reaches zero. All five digits must exceed 0.2 N in every scored frame. The target is `stopped_all = 1.0`. A null value means there was no qualifying stop. Use `stopped_duty` to identify individual fingers that lifted.
- **Upright walking** — Both fingers must take at least 12 steps each and step during the last second. Require at least 75% alternation, 40% single support, at most 1 N on other links and a passing velocity check.

The recorder reports both full-episode error and `moving_planar_mae_m_s` / `moving_yaw_mae_rad_s` for frames with a nonzero command, including starts and pure turns. All three command magnitudes must be at most 1e−5 for a frame to count as standing. The moving errors and `moving_action_clip_fraction` are null if no movement was requested. The projected error `command_axis_mae_m_s` only includes translation commands and is null for a pure turn or a stationary trial.

### Check a ground roll

A pass requires a full three-second episode without crossing a joint position limit. The measured rotation must be within 0.09 turns of one revolution using gravity and within 0.24 turns using integrated body-axis motion. The peak inverted gravity component must exceed 0.80. The palm must touch the floor between 0.5 and 1.5 s.

Over the last 0.5 s, require mean upright cosine above 0.92, mean fingertip contact count of at least two, no palm contact and mean spin below 1.5 rad/s. The separate `all_supported` diagnostic checks whether each digit carried more than 0.2 N for at least half of that interval. It does not determine roll success.

### Joint limits and action clipping

- `min_joint_margin_deg` is the smallest distance to either joint limit across all 20 joints. The recorder checks the initial pose and every physics step, including the step before reset. A negative value means the joint crossed a limit.
- `joint_limit_steps` counts 20 ms control intervals with at least one excursion. `first_joint_limit_step` gives the first affected interval or null. `min_margin_joint` and `min_margin_step` identify the joint and interval with the smallest margin, which can occur later. Steps and SDK joint indices start at zero. The per-joint minima are stored in `trace.npz` as `joint_margin` in radians.
- `action_clip_fraction` measures the fraction of policy outputs outside [−1, 1] before target scaling. `action_near_limit_fraction` includes every output with an absolute value of at least 0.95. Both count individual joint commands before smoothing and target bounds. PPO probability-ratio clipping is a separate optimizer statistic. A bounded actor can still drive a joint beyond its physical limit.
- `peak_speed_ratio` compares the fastest measured motion of each joint with its motor's no-load speed and reports the largest ratio. The drive loses torque in the direction of motion at that speed but can still brake. Contact and coupled motion can drive a joint faster.
- `above_no_load_fraction` counts joint samples above their respective no-load speeds divided by all joint samples at the ends of physics steps. Inspect both the peak and the duration before considering a hardware test. The `landed` check does not enforce a velocity limit.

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

## Policy evaluation

These measurements use the **bundled gallery checkpoints** and their saved controllers. Each row reports 256 first episodes per condition. The 95% Wilson intervals describe reset variability for one checkpoint. The [gallery](../README.md#simulation-gallery) shows one independent fixed start. Earlier results informed checkpoint selection.

| Demo and checkpoint | ID without `-WujiHand2` | Preset | Play / 256 (95% CI) | Stress / 256 | Play median | Outputs > 1 in magnitude | Peak speed ratio | Joint excursions¹ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Omni course](../logs/z_rl/wuji_hand2_omni/2026-12-28_demo/model_15.pt) | `Velocity-Omni` | default | 256 (98.5–100.0%) | 256 | 0.02085 m/s MAE | 20.61% | 0.77 | 0 |
| [Two-finger walk](../logs/z_rl/wuji_hand2_biped_im/2026-12-26_demo/model_10800.pt) | `Velocity-Biped` | `im` | 256 (98.5–100.0%) | 256 | 100.0% alternation | 63.88% | 1.09 | 0 |
| [Forward roll](../logs/z_rl/wuji_hand2_flip/2026-12-28_demo/model_31.pt) | `Flip` | `forward` | 256 (98.5–100.0%) | 66 | 0.805 turns | 5.20% | 1.73 | 0 |
| [Side roll](../logs/z_rl/wuji_hand2_side_flip/2026-12-28_demo/model_2.pt) | `Flip` | `side` | 256 (98.5–100.0%) | 100 | 0.963 turns | 1.23% | 1.56 | 0 |
| [Self-righting](../logs/z_rl/wuji_hand2_side_recovery/2026-12-26_demo/model_1400.pt) | `Recovery-Side` | default | 256 (98.5–100.0%) | 253 | 3.89° final tilt | 3.33% | 3.72 | 75 |
| [Vertical jump](../logs/z_rl/wuji_hand2_jump/2026-12-26_demo/model_1100.pt) | `Jump` | default | 245 (92.5–97.6%) | 135 | 13.5 mm CoM rise | 4.50% | 2.19 | 3 |
| [Forward jump](../logs/z_rl/wuji_hand2_long_jump/2026-12-26_demo/model_1100.pt) | `Jump` | `long` | 256 (98.5–100.0%) | 182 | 66.4 mm in flight | 8.83% | 2.58 | 0 |
| [Jump turn](../logs/z_rl/wuji_hand2_jump_turn/2026-12-26_demo/model_1050.pt) | `Jump` | `turn` | 256 (98.5–100.0%) | 206 | 44.1° in flight | 3.94% | 1.25 | 0 |
| [Cube push](../logs/z_rl/wuji_hand2_push_cube/2026-12-26_demo/model_100.pt) | `Push-Cube` | default | 255 (97.8–99.9%) | 213 | 43.5 cm cube travel | 0.65% | 0.92 | 0 |
| [Index wave](../logs/z_rl/wuji_hand2_wave/2026-12-26_demo/model_300.pt) | `Balance` | `wave` | 256 (98.5–100.0%) | 162 | 82.1 mm span | 1.03% | 1.75 | 0 |
| [Fingertip dips](../logs/z_rl/wuji_hand2_dip/2026-12-26_demo/model_600.pt) | `Balance` | default | 246 (93.0–97.9%) | 89 | 59.0 mm span | 0.27% | 1.10 | 0 |
| [Side sway](../logs/z_rl/wuji_hand2_sway/2026-12-26_demo/model_900.pt) | `Balance` | `sway` | 247 (93.5–98.1%) | 105 | 0.873 span | 3.70% | 1.75 | 0 |

The roll column uses body-axis rotation. The [landing check](#check-a-ground-roll) also measures gravity-based rotation. Each demo links to its weights. Keep the adjacent `params/env.yaml` for the saved controller and motion settings. The recorder stores the SHA-256 hashes of both files in `metrics.json`.

¹ Joint excursions count Play episodes with at least one joint outside its position limits. Output and speed columns give Play medians. Biped uses native joint scales and drives, so its output column measures magnitude alone and its speed ratio uses WH120 speeds as a reference. Several policies exceed no-load speeds in simulation. These results establish no hardware speed or safety margin.

For Balance, span is the smaller of the two cycle ranges in each episode. The wave scores the index marker and support count, without requiring all four other fingers to stay planted. All three jump policies have a median measured flight time of 0.12 s in Play. Jump distances and yaw exclude travel before liftoff and after landing.

### Walking and stopping

Completion means staying up for 20 s. Tracking errors are medians of per-episode mean planar error (Euclidean norm) and mean absolute yaw-rate error. The [standard course](../logs/z_rl/wuji_hand2_omni/2026-12-28_demo/course.csv) tests direction changes, combined commands and two stops. The [desk demonstration](../logs/z_rl/wuji_hand2_omni/2026-12-28_demo/desk.csv) uses lower speeds and a different path.

| Course | Env | Planar (m/s) | Yaw (rad/s) | Moving only (m/s, rad/s) | Outside joint limits | All five throughout stops | Median stop frames with all five |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | Play | 0.02085 | 0.07214 | 0.02400, 0.08453 | 0/256 | 256/256 | 100.00% |
| Standard | Stress | 0.02423 | 0.09619 | 0.02759, 0.11268 | 0/256 | 109/256 | 99.33% |
| Desk | Play | 0.02208 | 0.07806 | 0.02423, 0.08774 | 0/256 | 256/256 | 100.00% |
| Desk | Stress | 0.02368 | 0.08863 | 0.02599, 0.09853 | 0/256 | 108/256 | 99.33% |

Each stop leaves 0.5 s for settling. We count a fully supported episode only if all five tips exceed 0.2 N on every scored stop frame. A near-perfect median can hide frequent brief losses. The moving contact columns below show per-finger median duty factors. [Participation](#contact-and-tracking) also checks load share and longest swing.

| Course | Env | Thumb | Index | Middle | Ring | Little | All participated |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | Play | 83.3% | 55.7% | 53.7% | 57.2% | 60.9% | 256/256 |
| Standard | Stress | 79.5% | 53.2% | 47.3% | 50.8% | 61.1% | 250/256 |
| Desk | Play | 88.8% | 58.1% | 60.3% | 61.9% | 62.7% | 256/256 |
| Desk | Stress | 84.8% | 54.5% | 54.3% | 54.7% | 62.1% | 256/256 |

## Checkpoint provenance

Use Git LFS to download the linked weights. They are inference artifacts. The training defaults above cannot recreate the gallery’s exact actors. The desk recording has no synchronized command log or verified hardware checkpoint ID.

- **Omni.** Model 15 combines Z-RL PPO fine-tuning with simulation search over actor parameters, per-digit scaling, the standing target and filtering. The same controller handles the desk route, standard course and arc. At zero command the saved standing target takes over. The contact result therefore includes controller behavior.
- **Two-finger walking.** The bundled index–middle checkpoint includes multiple training stages and uses a 0.232 s gait period. The middle–ring variant is available as a training preset.
- **Forward and side rolls.** The forward actor retained the earlier hidden layers and used output-layer search and fitting in simulation. The side actor also received Z-RL PPO fine-tuning. Both controllers start fading residual motion at 1.7 s over 0.65 s. The labels 31 and 2 identify candidates, as does 15 for Omni. These are inference artifacts without a reproducible optimizer history.
- **Jump, Balance, Push and Recovery.** The gallery retains the original runs and their individual timing and controller settings. See the [archived experiment descriptions](https://github.com/syw-robotics/wuji_hand_locolab/blob/f73c9054571204453d660c17be44b0dcd8ed7bc8/docs/evaluation.md) for historical training stages and sensitivity tests.
