# Hand locomotion experiments

[Gallery](../README.md#simulation-gallery) · [Task IDs and presets](locomotion.md#task-catalog) · [Acceptance checks](locomotion.md#record-a-rollout)

These are simulation measurements of individual Z-RL policies. The hardware footage in the walking comparison has no synchronized commands or verified checkpoint identity. It cannot establish a numerical sim-to-real gap.

## Policy evaluation

Each row uses a frozen checkpoint and 256 randomized first episodes in one process. The **Play** column uses the task's playback configuration with seed 271828. The **Stress** column uses the training configuration with seed 161803, including observation noise and startup randomization. Both conditions include early failures. Roll, Jump, Push and Balance checks reject episodes with a joint excursion. Walking and recovery report excursions separately. The 95% Wilson intervals describe reset variability for a fixed policy. They do not describe variation across training runs.

The gallery uses one fixed start per policy (seed 31415). We previously used simulation results to choose checkpoints and controller settings. Treat these as development results. Success depends on the [motion checks](../source/wuji_hand_locolab/wuji_hand_locolab/utils/locomotion/metrics.py) and is independent of reward totals.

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

The table reports projection of body angular increments for rolls. The independent gravity-based roll count also has to be within 0.09 of a full turn. Each link opens the corresponding set of weights. Use Git LFS to fetch the checkpoint and keep its adjacent `params/env.yaml`. These small files store the playback fields consumed by the task, including the motion selector where applicable. The recorder stores the SHA-256 hashes of both files in `metrics.json`.

¹ Episodes with at least one joint position limit excursion in Play. Output and speed columns are medians over Play episodes, computed from each rollout’s raw actor output fraction and maximum joint speed divided by that motor’s no-load speed. The Biped action uses separate per-joint scales, so its output statistic does not imply controller clipping. The speed ratios above 1 and the joint excursions rule out a hardware-readiness claim. The contact tests and the rollout videos only establish simulated behavior.

For Balance, span is the smaller of the two cycle ranges in each episode. The wave scores the index marker and support count, without requiring all four other fingers to stay planted. All three jump policies have a median measured flight time of 0.12 s in Play. Jump distances and yaw exclude travel before liftoff and after landing.

### Walking and stopping

Completion means staying up for 20 s. Tracking errors are medians of per-episode mean planar error (Euclidean norm) and mean absolute yaw-rate error. The [standard course](../logs/z_rl/wuji_hand2_omni/2026-12-28_demo/course.csv) tests direction changes, combined commands and two stops. The [desk demonstration](../logs/z_rl/wuji_hand2_omni/2026-12-28_demo/desk.csv) uses lower speeds and a different path.

| Course | Env | Planar (m/s) | Yaw (rad/s) | Moving only (m/s, rad/s) | Outside joint limits | All five throughout stops | Median stop frames with all five |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous standard | Play | 0.02183 | 0.07808 | 0.02414, 0.08698 | 150/256 | 0/256 | 10.67% |
| Previous standard | Stress | 0.02701 | 0.10367 | 0.02928, 0.11454 | 116/256 | 0/256 | 2.67% |
| Standard | Play | 0.02085 | 0.07214 | 0.02400, 0.08453 | 0/256 | 256/256 | 100.00% |
| Standard | Stress | 0.02423 | 0.09619 | 0.02759, 0.11268 | 0/256 | 109/256 | 99.33% |
| Desk | Play | 0.02208 | 0.07806 | 0.02423, 0.08774 | 0/256 | 256/256 | 100.00% |
| Desk | Stress | 0.02368 | 0.08863 | 0.02599, 0.09853 | 0/256 | 108/256 | 99.33% |

Each stop leaves 0.5 s for settling. We count a fully supported episode only if all five tips exceed 0.2 N on every scored stop frame. A near-perfect median can hide frequent brief losses. The moving contact columns below show per-finger median duty factors. [Participation](locomotion.md#contact-and-tracking) also checks load share and longest swing.

| Course | Env | Thumb | Index | Middle | Ring | Little | All participated |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous standard | Play | 83.1% | 54.7% | 58.4% | 56.5% | 62.1% | 256/256 |
| Previous standard | Stress | 78.7% | 51.7% | 51.3% | 50.4% | 61.5% | 255/256 |
| Standard | Play | 83.3% | 55.7% | 53.7% | 57.2% | 60.9% | 256/256 |
| Standard | Stress | 79.5% | 53.2% | 47.3% | 50.8% | 61.1% | 250/256 |
| Desk | Play | 88.8% | 58.1% | 60.3% | 61.9% | 62.7% | 256/256 |
| Desk | Stress | 84.8% | 54.5% | 54.3% | 54.7% | 62.1% | 256/256 |

### Comparison with the previous branch

We replayed [the previous checkpoints](https://github.com/syw-robotics/wuji_hand_locolab/tree/b5a649398d8babb9fe074b50fd610476ac7b6e1b/logs/z_rl) and the bundled candidates under the same recorder, reset seeds and episode budgets. Each checkpoint uses its own controller parameters. These comparisons measure the combined system. They cannot isolate a reward change.

| Motion | Env | Completed or landed / 256 | Output beyond ±1 | Peak speed ratio | Episodes outside limits |
| --- | --- | ---: | ---: | ---: | ---: |
| Standard | Play | 256 → 256 | 30.09% → 20.61% | 0.69 → 0.77 | 150 → 0 |
| Standard | Stress | 256 → 256 | 30.52% → 20.72% | 0.79 → 0.82 | 116 → 0 |
| Forward roll | Play | 255 → 256 | 5.63% → 5.20% | 1.78 → 1.73 | 0 → 0 |
| Forward roll | Stress | 54 → 66 | 5.27% → 5.03% | 1.83 → 1.82 | 7 → 5 |
| Side roll | Play | 256 → 256 | 2.00% → 1.23% | 1.54 → 1.56 | 0 → 0 |
| Side roll | Stress | 48 → 100 | 2.03% → 1.30% | 1.62 → 1.63 | 0 → 0 |

The output column includes every frame, including the 5 s of zero commands on the standard course. The new controller ignores policy targets during those stops. In a separate repeat with the same seeds, **moving-only** output exceedance fell from 29.75% to 25.80% in Play and from 30.02% to 26.21% under stress. Desk values were 25.75% and 26.43%. Each figure is the median of 256 episodes. This statistic measures raw policy output before the controller applies bounds.

Moving participation under stress fell from 255 to 250 of 256 on the standard course. Continuous support across both stops rose from 0 to 109 of 256. On the standard Play course, the median loaded-tip sliding speed fell from 0.0201 to 0.0171 m/s. Wrist roll and pitch speed RMS rose from 0.370 to 0.390 rad/s. Both rolls still fail frequently under randomization. Neither their success check nor the motor model enforces a hard joint-speed cap.

## Reproduce a measurement

Install the [extension](../README.md#installation), then run these commands in the checkout. This example evaluates the turning jump. Change the ID, preset and checkpoint together for another row.

```bash
model=logs/z_rl/wuji_hand2_jump_turn/2026-12-26_demo/model_1050.pt
git lfs pull --include="$model"
python scripts/tools/record_hand_rollout.py --task Jump-WujiHand2 presets=turn \
    --checkpoint "$model" --physics newton_mjwarp --viz none --seed 271828 \
    --num_envs 256 --no-video --output outputs/turn
```

Read `outputs/turn/model_1050/trials.json` for per-episode metrics and `metrics.json` for the checkpoint SHA-256, selection and counts. For stress evaluation, add `--train_env_cfg`, use seed 161803 and a separate output directory. For the gallery, use `--num_envs 1 --seed 31415 --clean` and remove `--no-video`. For the Omni evaluation, pass the [standard course](../logs/z_rl/wuji_hand2_omni/2026-12-28_demo/course.csv) with `--course-file`. The gallery's arc uses `--twist 0.06 0 0.19`.

## Checkpoint provenance

The bundled policies come from earlier runs. Training with the current defaults will not reproduce these weights. We verified that the training entry points run from random initialization for all seven tasks (101 updates for Omni and three each for the others). This checks the training path only. The videos and evaluation use previously trained actors and their saved controllers.

- **Omni.** Model 15 combines Z-RL PPO fine-tuning with simulation search over actor parameters, per-digit scaling, the standing target and filtering. The same controller handles the desk route, standard course and arc. At zero command the saved standing target takes over. The contact result therefore includes controller behavior.
- **Self-righting.** The gallery retains model 1400 from the earlier recovery run.
- **Two-finger walk.** The final index–middle stage resumed at 9200 with 4096 environments, seed 42 and 1601 iterations. It saved every 200 iterations. Its gait period was 0.232 s, with 24 steps per environment, 4 epochs, 4 minibatches, an adaptive learning rate starting at 0.001, target KL 0.0065 and entropy coefficient 0.00032. The saved label 10800 includes the previous stages. A fresh run with the default 4001 iterations does not include them.
- **Forward and side rolls.** The forward actor retained the earlier hidden layers and used output-layer search and fitting in simulation. The side actor also received Z-RL PPO fine-tuning. Both controllers start fading residual motion at 1.7 s over 0.65 s. The labels 31 and 2 identify candidates, as does 15 for Omni. These are inference artifacts without a reproducible optimizer history.

## Training settings for Jump, Balance and Push

The runs used [LocoLab dev-lab3.0](https://github.com/syw-robotics/LocoLab/tree/2f359c160850fc70373e285c6355181b1521430e), Z-RL 0.2.0, Isaac Lab 3.1.0 source, Python 3.12.16, PyTorch 2.11.0+cu128, Newton 1.10.0.dev0, MuJoCo Warp 4.1.0 and Warp 1.20.1. Training and evaluation ran on remote NVIDIA L20X GPUs. Floating-point reductions and contact dynamics can change results across runs.

- **Controller.** The default physics rate is 200 Hz. The actor updates 20 joint targets at 50 Hz. For Jump, Balance and Push the IMU has no injected delay. The comparison Omni policy and both rolls add one control step of delay to projected gravity and angular velocity. The rolls and the refined turning jump use 1 ms physics steps. A 20 ms policy period alone does not model 20 ms of IMU latency.
- **Observations.** The actor receives projected gravity, angular velocity, normalized joint positions, finite-difference joint velocities, previous actions and a command. Jump and Balance replace the twist with sines and cosines of episode time at periods of 4, 8 and 16 s. Push adds the simulated cube position in the mount frame. The critic also observes root velocity, root height and fingertip state. See the [observation terms](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/velocity/config/wuji_hand2/mdp_cfg/observations_cfg.py).
- **Action and motor model.** These tasks clip each policy output to [−1, 1], apply position scale and bounds, then interpolate from the last target toward the new one. Scale and interpolation coefficient are 1 rad and 0.8 for Jump and Balance, 0.5 rad and 0.32 for Push. Per-joint motoring torque tapers linearly to zero at no-load speed. Braking remains available. External loads and coupling can still accelerate a joint beyond that speed.
- **Optimizer.** Z-RL uses [clipped PPO](https://arxiv.org/abs/1707.06347) and [generalized advantage estimation](https://arxiv.org/abs/1506.02438). Actor and critic are separate normalized-input ELU networks with widths 512, 256 and 128. Each update uses 24 steps per environment, 5 epochs and 4 minibatches. Adam uses a fixed learning rate of 0.0003 unless specified below. Discount is 0.99, GAE λ is 0.95, PPO clip is 0.2, clipped value loss coefficient is 1 and maximum gradient norm is 1. PPO clipping limits policy updates. The action clipping diagnostic measures the controller inputs.
- **Randomization.** The [training events](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/velocity/config/wuji_hand2/mdp_cfg/events_cfg.py) vary sliding friction (0.35–1.4), torsional friction (0.5–2×), contact stiffness (1–4×), PD gains (0.9–1.1× and 0.8–1.1×), encoder bias (±0.01 rad), armature (0.5–2×), joint friction (0.5–1.5×), torque limits (0.7–1.05×), finger mass (0.4–1.5×) and palm mass (0.9–1.1×). There are no external pushes in Jump, Balance or Push. Play keeps reset perturbations while disabling observation corruption and the startup dynamics draws. On the new tasks, the hand starts within ±5 mm in X/Y, ±2 mm in Z, ±0.03 rad in roll and pitch, with joint position offsets up to 0.02 rad. Initial yaw spans ±π for Jump and Balance. Push uses ±0.05 rad yaw and ±8 mm lateral cube displacement. The stress tests vary several factors together and cannot identify the cause of a failure.

| Objective | Parallel environments | Initial Gaussian std | Entropy coefficient | Training schedule for the displayed policy |
| --- | ---: | ---: | ---: | --- |
| Vertical jump | 3072 | 0.35 | 0.002 | Seed 42, checkpoint 1100 |
| Jump turn | 3072 → 1024 | 0.35 | 0.002 | Seed 42, resume 900 with 1 ms physics, gated height shaping and learning rate 0.00012, checkpoint 1050 |
| Forward jump | 3072 → 2048 | 0.35 | 0.002 | Seed 42, resume 900 with the in-flight progress term, learning rate 0.00019, checkpoint 1100 |
| Cube push | 1536 | 0.4 | 0.005 | Seed 42, checkpoint 100 |
| Index wave | 1536 | 0.25 | 0.0005 | Seed 42, checkpoint 300 |
| Fingertip dips | 1536 | 0.25 | 0.0005 | Seed 42, resume 400 with support weight 7.5, upright cosine threshold 0.75 and learning rate 0.00016, checkpoint 600 |
| Side sway | 1536 | 0.25 | 0.0005 | Seed 42, same support settings as dips from 400 to 600, then support weight 26, three target tips, minimum upright cosine 0.70 and learning rate 0.0002 to checkpoint 900 |

Checkpoint numbers are the runner's saved iteration labels. Each initial jump run used 1201 iterations and saved every 100. All three jumps first trained with mount height shaping even during contact. Their initial launch objective used velocity in the body frame (`env.rewards.launch.params.heading_only=false`). The current default projects velocity onto a horizontal heading so tilting the hand cannot convert upward motion into forward speed. Early training used the maximum link load for the flight bonus. The current implementation and all reported acceptance tests use the sum over the hand. The commands below replicate the training schedule with the current contact check. Use the published weights to replay the measurements.

For the forward jump, start with zero progress weight and then enable the `long` preset's airborne progress term.

```bash
python -m locolab.entrypoints.z_rl.train --task Jump-WujiHand2 presets=long \
    --physics newton_mjwarp --viz none --seed 42 --logger tensorboard \
    --num_envs 3072 --max_iterations 1201 agent.save_interval=100 \
    env.rewards.launch.params.heading_only=false env.rewards.launch.params.progress=0
python -m locolab.entrypoints.z_rl.train --task Jump-WujiHand2 presets=long \
    --physics newton_mjwarp --viz none --seed 42 --logger tensorboard \
    --num_envs 2048 --resume --load_run "$RUN" --checkpoint model_900.pt \
    --max_iterations 451 agent.save_interval=50 agent.algorithm.learning_rate=0.00019 \
    env.rewards.launch.params.heading_only=false
```

Set `RUN` to the first command's run directory name under `logs/z_rl/wuji_hand2_long_jump/`. For the vertical jump, run only the first command and omit the preset and progress override. For the turning jump, replace `presets=long` by `presets=turn` in the first command. Then set `RUN` to that directory name under `logs/z_rl/wuji_hand2_jump_turn/` and refine with the following command. The displayed checkpoint was saved at 1050 during this run.

```bash
python -m locolab.entrypoints.z_rl.train --task Jump-WujiHand2 presets=turn \
    --physics newton_mjwarp --viz none --seed 42 --logger tensorboard \
    --num_envs 1024 --resume --load_run "$RUN" --checkpoint model_900.pt \
    --max_iterations 201 agent.save_interval=50 agent.algorithm.learning_rate=0.00012 \
    env.sim.dt=0.001 env.decimation=20 env.sim.render_interval=20 \
    env.rewards.flight.params.require_flight=true
```

A separate run for each jump required contact-free height credit from the beginning. At checkpoint 1200, all three failed the acceptance test on all 64 development resets. This motivated keeping early height shaping. These runs also used the revised velocity frame and load test, so the effect of any one change is uncertain.

To train Balance, use the preset from the table, seed 42, 1536 environments, 801 initial iterations and a save interval of 100. The wave uses the initial run. For dips and sway, resume from 400 with `--max_iterations 351 agent.save_interval=50` and the following overrides.

```bash
env.rewards.support.weight=7.5 env.rewards.support.params.min_upright=0.75 agent.algorithm.learning_rate=0.00016
```

For sway, resume again from 600 with `--max_iterations 501 agent.save_interval=100`. The default 801 iterations apply only to the initial run. Set `env.rewards.support.weight=26`, `env.rewards.support.params.target_tips=3`, `env.rewards.support.params.min_upright=0.70` and `agent.algorithm.learning_rate=0.0002`. A 30° tilt is part of the target. The default support bonus cuts off near 23°, which conflicts with that command.

## What the rewards measure

- **Omni and Push.** Both use the [same walking objective](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/velocity/config/wuji_hand2/mdp_cfg/rewards_cfg.py). LocoLab provides velocity tracking, the stuck penalty, foot sliding and seven regularizers. The only hand-specific term estimates the fraction of time each finger supports the hand while moving and scores simultaneous contact at rest. The native velocity reward tracks the mount’s center of mass. The recorder evaluates the origin of the mount. Their speeds differ during rotation.
- **Jump.** [Takeoff and flight](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/agility/mdp/jump.py) reward rising speed during 0.52–0.64 s, target forward or yaw speed during 0.56–0.82 s and fingertip clearance during 0.60–0.88 s. The forward and turning presets target 0.70 m/s and 7 rad/s respectively. A rotating mount can move without carrying the whole hand forward. The forward policy therefore also rewards mass-weighted airborne speed along the heading. Evaluation measures center-of-mass displacement along the heading at takeoff. [Landing terms](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/agility/config/wuji_hand2/mdp_cfg/jump_cfg.py) encourage support, posture and low spin after 1 s.
- **Balance.** [Height, lateral gravity or index-tip height](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/agility/mdp/balance.py) is compared with a periodic target at each step. The target affects reward only. The actor produces all joint commands. [Amplitude, timing and support](locomotion.md#check-a-balance-motion) are scored separately so a motionless policy cannot pass.
- **Push.** The [free cube task](../source/wuji_hand_locolab/wuji_hand_locolab/tasks/manager_based/locomotion/velocity/config/wuji_hand2/push_env_cfg.py) gives the hand an approach reward and a larger reward for moving the cube along world +X. Positive credit is capped at 0.14 m/s and both terms penalize lateral speed. The cube reward charges all backward motion, so pushing slowly and then pulling back quickly cannot earn net progress. Scoring uses cube displacement and maximum lateral drift over 4 s.

## Physics-step sensitivity

We held the policy interval at 20 ms and changed the solver and torque update interval from 5 ms to 1 ms. The same 256-reset protocol, seed and acceptance checks were used at each resolution. The tested actors came from the initial jump training runs. The interval affects both contact integration and torque updates. This sensitivity test measures solver dependence. Hardware limits need independent measurements.

| Initial jump policy | 5 ms passes | 1 ms passes | Median peak speed ratio at 5 ms → 1 ms | Episodes with a joint excursion at 5 ms → 1 ms |
| --- | ---: | ---: | ---: | ---: |
| Vertical, 1100 | 246 | 94 | 2.19 → 1.22 | 3 → 33 |
| Forward, 1100 | 256 | 251 | 2.58 → 1.84 | 0 → 0 |
| Turn, 900 | 254 | 256 | 2.27 → 1.33 | 0 → 0 |

Reproduce the 1 ms condition with `env.sim.dt=0.001 env.decimation=20 env.sim.render_interval=20`. A lower peak speed can coincide with a worse landing or a larger joint excursion. After 1 ms refinement, the turning jump at 1050 passed 64/64 development episodes. The best vertical checkpoint among 1150, 1200, 1250 and 1300 passed only 14/64. The gallery retains the 5 ms vertical policy and uses the refined 1 ms turn. The original 5 ms turn passed 168/256 under stress.

## Variation across training runs

We trained each push configuration with seeds 42, 43 and 44. Each entry is the number of passes out of 256, in that seed order. The same evaluation seed and randomized-reset protocol apply throughout. A passing episode must move the cube 20 cm, stay within the 10 cm lateral corridor, finish upright and avoid palm contact and joint-limit excursions.

| Training condition | Checkpoint 100 | Checkpoint 300 |
| --- | --- | --- |
| Initial push reward | 251 / 113 / 91 | 237 / 0 / 46 |
| Stronger joint-limit penalty, weight −30 instead of −1 | 245 / 151 / 206 | 256 / 187 / 256 |
| Full cost for backward motion and action L2 weight −0.05 | 248 / 223 / 134 | 255 / 110 / 255 |
| Full cost for backward motion and action L2 weight −0.20 | **256 / 236 / 255** | 255 / 253 / 256 |

The first two conditions capped both positive and negative forward speed and had no action magnitude penalty. In the first condition, seeds 43 and 44 resumed at 100, while seed 42 continued uninterrupted. The other runs were uninterrupted. The number of episodes with joint excursions at 300 fell from 18 / 256 / 210 to 0 / 0 / 0 in the second condition. This comparison also differs in resume behavior. The third condition changed two terms together, so it cannot isolate their individual effects.

The fourth condition used the earlier walking rewards and produced the bundled Push policy. Each run in this group used 301 iterations with an interval of 100 between saves. At 100, the median output fractions above unit magnitude were 0.65%, 0.49% and 0.10%. At 300 they reached 10.87%, 1.82% and 8.50%. The gallery uses seed 42 at 100. At 200, seed 43 passed only 4/256, while both other seeds passed 256/256. Learning was non-monotonic. These comparisons are exploratory because configuration choices were informed by earlier evaluations.

To repeat that historical training setup, use the [previous source](https://github.com/syw-robotics/wuji_hand_locolab/tree/b5a649398d8babb9fe074b50fd610476ac7b6e1b) and run `python -m locolab.entrypoints.z_rl.train --task Push-Cube-WujiHand2 --physics newton_mjwarp --viz none --num_envs 1536 --seed 42 --max_iterations 101 --logger tensorboard`. To repeat the longer runs use `--max_iterations 301` and vary `--seed`.

The distinction between evaluation episodes and independent training runs follows [Deep Reinforcement Learning That Matters](https://arxiv.org/abs/1709.06560) and [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264). A comparison of algorithms would require matched training budgets, more independent seeds and uncertainty over training runs.
