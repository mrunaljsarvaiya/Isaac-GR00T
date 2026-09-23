# Baseline results — RoboCasa GR1 Tabletop and DexJoCo single-arm

Generated 2026-09-22T21:07:27-07:00 from the raw result files (regenerate: `uv run python /scr/mrunal/dex/make_ablation_report.py`).

These are the **unmodified-data baselines**. Dataset variants (e.g. degraded demonstration precision) are to be compared against these, per task, using the same eval protocol.

**Model for every run:** `nvidia/GR00T-N1.7-3B`, full fine-tune, Cosmos-Reason2-2B backbone. Published numbers in these tables came from *different* models/protocols (RoboCasa: NVIDIA's 60K-step 8-GPU 24-task run; DexJoCo: GR00T-N1.5 LoRA and pi0.5, single-task) and are **reference points, not targets**.

**Code:** Isaac-GR00T `36e089d`, DexJoCo `8d23b0f`. **Hardware:** 1x H200 (Slurm job 6718, physical GPU 4).


---

## 1. RoboCasa GR1 Tabletop (3 tasks, multi-task policy)

Data: `nvidia/PhysicalAI-Robotics-GR00T-Teleop-Sim`, 1000 demos/task, 1,109,409 frames, 256x256 ego view @20 fps. Training: 22,000 steps, effective batch 512, 14 h 02 m, 225 samples/s. Eval: 20 episodes/task, `n_envs=5`, `max_episode_steps=720`, `n_action_steps=8`, seed 42.

| step | BottleToCabinet | CanToDrawer | WineToCabinet | pooled |
| --- | --- | --- | --- | --- |
| 2000 | 0/20 (0%) | - | - | **0.0%** |
| 6000 | 0/20 (0%) | 0/20 (0%) | 0/20 (0%) | **0.0%** |
| 10000 | 2/20 (10%) | 1/20 (5%) | 2/20 (10%) | **8.3%** |
| 14000 | 3/21 (14%) | 3/21 (14%) | 5/21 (24%) | **17.5%** |
| 18000 | 11/20 (55%) | 11/20 (55%) | 11/20 (55%) | **55.0%** |
| 22000 | 12/20 (60%) | 15/20 (75%) | 7/20 (35%) | **56.7%** |
| *published* | *70%* | *70%* | *65%* | *68.3%* |

**Best: step 22000 — 34/60 = 56.7%** (95% CI 44–68%). Success was still rising at the final step; training loss plateaued ~step 12K, so loss was a poor proxy for capability.


---

## 2. DexJoCo single-arm (per-task policies)

Data: `DexJoCo/DexJoCo-Datasets-LeRobot` (LeRobot v3.0 -> converted to v2.1), 100 human-teleop demos/task, 30 fps, 640x640, base + wrist cameras. **Actions rewritten rotvec -> rot6d** (hand orientation sits near 180 deg; absolute rotvec targets wrap by 2*pi 2-5x/episode). Training: 7,500 steps x batch 128 = 960K samples/task (matches DexJoCo's pi0.5 sample budget of 32 x 30K), 30-step action chunk. Eval: 25 episodes/task, `n_envs=4`, seed 0, rand-obj, env-owned step limit (1000/1200), `n_action_steps=8`, checkpoint 7500.

| task | ours (25 eps) | 95% CI | GR00T-N1.5 | pi0.5 | DP-T | open-loop MSE (3 traj) | [ORIENT] audit | train |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hammer_nail | **14/25 = 56%** | 37–73% | 67.3% | 84.7% | 81.3% | 0.0022 / 0.0032 / 0.0014 | PASS (fails 0, jumps 414) | 5.4 h |
| water_plant | **19/25 = 76%** | 57–89% | 72.7% | 88.7% | 84.0% | 0.0011 / 0.0014 / 0.0012 | PASS (fails 0, jumps 91) | 5.1 h |
| click_mouse | **15/25 = 60%** | 41–77% | 85.3% | 64.7% | 62.0% | 0.0012 / 0.0017 / 0.0118 | PASS (fails 0, jumps 2965) | 5.1 h |
| pick_bucket | **20/25 = 80%** | 61–91% | 72.0% | 84.0% | 83.3% | 0.0039 / 0.0055 / 0.0010 | PASS (fails 0, jumps 240) | 5.5 h |
| fold_glasses | **15/25 = 60%** | 41–77% | 27.3% | 72.0% | 53.3% | 0.0042 / 0.0042 / 0.0092 | PASS (fails 0, jumps 201) | 5.0 h |

**Mean over the 5 evaluated tasks: 66.4%** (GR00T-N1.5 reference mean over the same tasks: 64.9%).


Videos: `results/dexjoco/eval/<task>/ckpt7500/videos/*.mp4` — two policy-input views (base + wrist) side by side with the instruction overlaid; `_s1` = success, `_s0` = failure.


---

## 3. Pipeline validation (evidence the stack is sound)

- **LIBERO-10 reproduction** with NVIDIA's released checkpoint: **189/202 = 93.56%** vs published 94.35% — the eval harness reproduces a published number.
- **Open-loop MSE** on every DexJoCo task: 0.0010–0.0118 (same range as the validated RoboCasa pipeline, 0.0014), predictions track ground truth on all dims incl. rot6d.
- **Camera parity**: wrapper frames match the training videos at pixel MAE 3.4–11.1 vs a noise floor of 3.6–7.8 (all 6 tasks).
- **Action replay**: recorded actions replayed through the eval wrapper track the recorded robot state to 0.6–35 mm / 0.4–10 deg; a deliberately wrong rot6d convention gives 15–102 deg.
- **[ORIENT] audits**: every training sample checked, 0 failures; per-task 'jump' counts match those predicted from each dataset's known frame-0 recording glitches (414 vs 408, 91 vs 96, 2965 vs 2990, 240 vs 242, 201 vs 205).


---

## 4. What else to record for dataset-variant comparisons

The tables above give one number per task. For attributing a **difference between dataset variants** to the data rather than to noise or setup drift, also store:


**Per-episode raw outcomes, not just the aggregate.** A CSV per (variant, task, checkpoint, seed)
with: episode index, env seed, success, episode length, termination reason, and the initial object
poses. Aggregates cannot be re-analysed; raw rows can (paired tests, subsetting by initial state,
bootstrap CIs).

**Paired evaluation on identical initial states.** Evaluate every variant on the *same* env seeds so
each episode is a matched pair. A paired test (McNemar / bootstrap over episodes) detects far
smaller differences than comparing independent 25-episode runs, where the 95% CI is ~+/-20 points.
This is the single highest-value change: it can cut the episodes needed by several-fold.

**Enough episodes to resolve the effect you care about.** At 25 episodes a 56% result has a 95% CI
of roughly 37-73%. Unpaired, ~150 episodes/task are needed to resolve a 10-point difference; paired,
far fewer. Decide the smallest difference worth detecting and size the eval to it.

**The full checkpoint curve, not only the final step.** RoboCasa success was still rising at the last
step while loss had plateaued. A variant that merely trains slower can look worse at a fixed step.
Evaluate the same checkpoint steps for every variant and record the whole curve.

**Exact data provenance per variant.** Noise type and magnitude, RNG seed for the corruption, which
fields were perturbed (action vs state vs pixels), and a content hash of the resulting dataset.
Plus the derived stats that actually feed the model: `meta/stats.json` (normalisation changes with
the data and is itself a confound) and frames/episodes retained.

**Training-side telemetry:** final and mean loss, the loss curve, throughput, wall-clock, effective
epochs, and the `[ORIENT]`-style integrity audit for that variant. Cheap to store, and the first
thing you check when a variant behaves oddly.

**Open-loop MSE per action group** (eef position, eef rotation, hand) rather than one pooled number.
It localises degradation to a channel - e.g. noise that hurts orientation but not position - and is
measurable without running the simulator at all.

**Failure-mode counts, not just success rate.** Classify failures (no grasp / grasp then drop /
wrong object / timeout with task incomplete). Two variants with equal success rates can fail in
different ways, which is usually the interesting finding.

**Environment and code versions:** sim commit, gymnasium/mujoco/robosuite versions, eval protocol
parameters (n_action_steps, step cap, randomisation setting), and the GPU/contention state. Policy
latency changed 40x depending on whether training shared the GPU; anything timing-sensitive must
record the conditions.

**Videos for a fixed sample of seeds per variant**, so qualitative comparison is possible across
variants on the same scenes rather than on whatever episodes happened to be recorded.

