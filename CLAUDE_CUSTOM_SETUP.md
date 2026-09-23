# dex_ws — GR00T N1.7 workspace

Working notes **and install guide** for the GR00T precision-sweep project. Read before
touching anything under `/scr/mrunal/dex`. The `CLAUDE.md` *inside* `Isaac-GR00T/` is
NVIDIA's own file — do not edit it.

Verified against the machine on 2026-09-22 (versions, SHAs, paths and sizes below are
measured, not remembered).

---

## 0. Hard rules for this machine

| Rule | Why |
| --- | --- |
| **Never set `CUDA_VISIBLE_DEVICES` from a login/job shell.** | The shell default is `""` (hides all GPUs). Setting `CVD=0` here targets **another user's GPU**. Inside the srun pane `CVD=0` already maps to the owned GPU. |
| **Dispatch all GPU work into the slurm-bound inner tmux server.** | `env -u TMUX tmux -L slurmjob-<jobid> new-window …`, or `slurm_tmux_run` from `poly_fly/slurm/helpers_tmux`. A pane started from the outer tmux lands in the *login* cgroup with no GPU binding. |
| **No heavy data in `/home/mrunal`.** | `/home` is ext4 and small. Everything goes to `/scr/mrunal/dex`; `~/dex_ws` is a symlink to `/scr/mrunal/dex/dex_ws`. |
| **Never `pkill -f <pattern>`.** | Matches our own shell → self-SIGTERM. Kill by explicit PID. |
| **Never edit a shell script while it is running.** | bash reads scripts incrementally; write a new file and `mv` it over (new inode). |
| **Ask before large downloads / installs.** | Standing instruction from Mrunal. |

Source `/scr/mrunal/dex/dex_env.sh` before *every* step. It redirects `UV_CACHE_DIR`,
`UV_PYTHON_INSTALL_DIR`, `HF_HOME`, `TORCH_HOME`, `TRITON_CACHE_DIR`,
`TORCHINDUCTOR_CACHE_DIR` onto `/scr`, reads `HF_TOKEN` from `~/.cache/huggingface/token`
(a few bytes, deliberately left on `/home`), and sets `MUJOCO_GL=egl`.

**Current allocation:** Slurm job 6718, node `sn4622126858`, physical **GPU 4** (H200 141 GB),
64 CPUs, 600 GB RAM, `EndTime=2026-10-14`. The inner tmux server dies with the job →
**always tee long runs to a file on `/scr`**.

---

## 1. Installing this stack on a new machine

Nothing here needs root. Everything is uv venvs + downloads. **Budget ~500 GB** for code,
venvs, caches and datasets; add checkpoints (~47 GB per DexJoCo task, ~24 GB per full
RoboCasa checkpoint).

### 1.1 System prerequisites (verified present here)
| Requirement | This machine | Notes |
| --- | --- | --- |
| NVIDIA driver | 570.133.20 | needs ≥ CUDA 12.8 runtime support; torch wheels are `cu128` |
| `uv` | 0.11.28 | the only package manager used |
| `git-lfs` | 3.0.2 | required for LIBERO assets |
| `ffmpeg` | 4.4.2 | torchcodec needs 4–7; also used by the v3→v2 converter |
| EGL / GLU | `libegl1`, `libglu1-mesa(-dev)`, `libgl1-mesa-dev` | headless MuJoCo rendering |
| Python | fetched by uv (3.11 + 3.12) | no system Python needed |

**Isaac Sim is NOT required** — every sim benchmark here is MuJoCo + robosuite.

### 1.2 Code
```bash
mkdir -p /scr/<user>/dex/dex_ws && cd /scr/<user>/dex/dex_ws
git clone --recurse-submodules https://github.com/NVIDIA/Isaac-GR00T
```
Pins actually in use:

| Repo | Commit | Notes |
| --- | --- | --- |
| Isaac-GR00T | `36e089d` on branch **`users/mrunal/dev`** ("add dexjoco support"), based on upstream `51d4c89` (`n1.7-release-18`) | **local-only branch, never pushed** — move it with `git bundle create dexws.bundle users/mrunal/dev` |
| ├ `external_dependencies/LIBERO` | `8f1084e` | submodule |
| ├ `external_dependencies/robocasa` | `d89d481` | submodule |
| ├ `external_dependencies/robocasa-gr1-tabletop-tasks` | `4840e67` | submodule; also supplies the GR-1 key converters |
| └ `external_dependencies/SimplerEnv` | `8a2d286` | submodule |
| `dexjoco` (brave-eai) | `8d23b0f` | clone into `dex_ws/dexjoco`, `--recurse-submodules` |
| `dexmimicgen` (NVlabs) | `940e8a1` | clone into `dex_ws/dexmimicgen` (only if redoing that phase) |

The branch `users/mrunal/dev` carries our additions: `gr00t/eval/sim/DexJoCo/*`,
`gr00t/eval/sim/DexMimicGen/*`, and two additive hooks (`env_utils.py`,
`rollout_policy.py`). **Everything else we wrote lives OUTSIDE the repo** — see §1.6.

### 1.3 Main venv + HF auth
```bash
source /scr/<user>/dex/dex_env.sh          # edit DEX_ROOT first
cd $GR00T_DIR && uv sync --python 3.12      # ~2 min, torch 2.9.0+cu128
hf auth login                               # then ACCEPT the gate for nvidia/Cosmos-Reason2-2B
```
`nvidia/Cosmos-Reason2-2B` is the VLM backbone every GR00T checkpoint loads and is **gated**;
`GR00T-N1.7-3B` and `GR00T-N1.7-LIBERO` are not. Verify with an actual ranged byte fetch of a
weight shard, not just `config.json` (a 403 only shows on the real download path).

### 1.4 Eval islands (one uv venv per benchmark — deliberately isolated)
Each benchmark pins a *different, mutually incompatible* mujoco/robosuite/gymnasium.
**Never merge them.** Measured contents:

| Island | Setup script | Python | Key pins | Size |
| --- | --- | --- | --- | --- |
| main (`.venv`) | `uv sync` | 3.12 | torch 2.9.0+cu128, gymnasium 1.2.2, transformers 4.57.3 | 15 G |
| `gr00t/eval/sim/LIBERO/libero_uv` | `setup_libero.sh` | 3.12 | mujoco 3.3.1, robosuite 1.4.0, gymnasium 0.29.1 | 11 G |
| `gr00t/eval/sim/robocasa-gr1-tabletop-tasks/robocasa_uv` | `setup_RoboCasaGR1TabletopTasks.sh` | 3.12 | mujoco 3.2.6, robosuite 1.5.1, gymnasium 0.29.1 | 8.0 G |
| `gr00t/eval/sim/DexMimicGen/dexmg_uv` | `setup_DexMimicGen.sh` | 3.12 | same pins as RoboCasa + `dexmimicgen` `--no-deps` | 7.9 G |
| `gr00t/eval/sim/DexJoCo/dexjoco_uv` | `setup_DexJoCo.sh` | **3.11** | mujoco 3.4.0, **gymnasium 1.0.0**, `dexjoco` `--no-deps` | 7.7 G |
| `scripts/lerobot_conversion/.venv` | its own README | 3.11 | lerobot 0.4.1 (pinned commit `c75455a6`) | 6.1 G |

Notes that will bite otherwise:
- **DexJoCo needs gymnasium ≥1.0** (its renderer passes `width`/`height` to `MujocoRenderer`);
  every other island needs 0.29.1 because `rollout_policy.py` relies on its autoreset layout.
  GR00T's loop was verified under 1.0 — see `verify_rollout_dexjoco.py`.
- DexJoCo declares `requires-python <3.12`; GR00T's rollout path has no 3.12-only syntax and is
  exposed to islands via a `gr00t.pth` file, not pip, so 3.11 is fine.
- `dexjoco` / `dexmimicgen` are installed `--no-deps` so their pins don't fight the island's.
- uv **hardlinks** venv contents from its cache and cannot cross filesystems → keep code,
  venvs and `UV_CACHE_DIR` on the same filesystem (this is why everything is on `/scr`).

### 1.5 Datasets (download + prep; nothing is usable raw)
| Benchmark | Source | Size | Prep required |
| --- | --- | --- | --- |
| RoboCasa GR1 | `nvidia/PhysicalAI-Robotics-GR00T-Teleop-Sim` | 39 G (24 tasks) | `prep_dataset.sh` — moves stale pickle aside, fixes `info.json` dtypes, snapshots pristine stats |
| DexJoCo | `DexJoCo/DexJoCo-Datasets-LeRobot` | 5.4 G (6 single-arm) → 11 G after conversion | `convert_v3_to_v2.py` per task, then `prep_dexjoco.py` (rot6d rewrite + `modality.json`) |
| DexMimicGen | `nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim` | 3.4 G (3 GR-1) | none (ships GR00T-flavored v2.0 + modality.json) |

**`hf download --include` is argparse `nargs="*"`**: put ALL patterns after ONE `--include`.
Repeating the flag silently keeps only the last pattern *and still exits 0*. Always verify a
per-task file inventory against the HF listing, never the exit code (`fetch_dexjoco.sh` shows
the pattern).

### 1.6 Files that live OUTSIDE the repo and must be copied too
Cloning Isaac-GR00T is **not** enough. Copy all of `/scr/mrunal/dex/*.sh`, `*.py` and
`configs/`:

| File | Purpose |
| --- | --- |
| `dex_env.sh` | env vars; **edit `DEX_ROOT` first on a new machine** |
| `configs/dexjoco_singlearm_config.py` | DexJoCo modality config + the in-training `[ORIENT]` hook |
| `configs/dexmg_gr1_config.py` | DexMimicGen GR-1 modality config |
| `prep_dexjoco.py`, `orient_check_dexjoco.py` | rot6d rewrite + its verification |
| `prep_dataset.sh`, `prep_dexmimicgen.sh` | dataset prep for the other two benchmarks |
| `fetch_*.sh` | rate-limit-resilient downloads |
| `run_dexjoco_train.sh`, `run_dexjoco_queue.sh`, `audit_orient.sh` | per-task training + `[ORIENT]` audit |
| `run_dexjoco_eval*.sh`, `openloop_dexjoco.sh`, `openloop_follower.sh` | eval + gates |
| `dexjoco_gate.py`, `verify_rollout_dexjoco.py`, `latency_probe.py` | correctness/perf checks |
| `make_ablation_report.py` | regenerates `Isaac-GR00T/ablation_reports/baseline_results.md` |
| `archive_ckpts*.sh` | hardlink checkpoints out of `--save_total_limit`'s reach |

### 1.7 What to copy vs regenerate when moving machines
- **Regenerate (do not copy):** `cache/uv` (36 G), `cache/uv-python`, all `.venv` dirs — rebuild
  from the setup scripts; venvs are not relocatable.
- **Re-download:** datasets (cheap; DexJoCo 5.4 G in ~1 min, RoboCasa 39 G took ~5 h with HF
  rate limiting) and `cache/hf` (12 G).
- **Copy if you want the results:** `results/` (logs, videos, run logs), trained checkpoints
  (`train_dexjoco_*` 47 G each, `ckpt_archive*`), and the `git bundle` of `users/mrunal/dev`.
- **Machine-specific, must be changed:** `DEX_ROOT` in `dex_env.sh`; the slurm job id in the
  tmux socket (`slurmjob-6718`); the physical GPU index; HF token path; eval ports (5761–5771
  here, all chosen because 5555 was taken by another user).

### 1.8 Verification ladder (run in this order; each catches a different failure)
1. `uv run python -c "import gr00t"` in the main venv.
2. Island import smoke test (end of each `setup_*.sh`) — **expect exit 1 on the EGL test
   outside the slurm pane**, see §4.5; re-verify inside the pane.
3. **GPU binding:** launch a trivial torch job in the slurm tmux pane, confirm with
   `nvidia-smi` (from *outside*) that the PID sits on the owned physical GPU.
4. **Data:** episode counts = parquet files = mp4 files; parquet rows sum to `total_frames`.
5. **Orientation (DexJoCo only):** `orient_check_dexjoco.py <task_dir>` → `[ORIENT][PREFLIGHT] PASS`.
6. **Camera parity + action replay:** `dexjoco_gate.py` — wrapper frames must match the training
   videos near the dataset's own noise floor, and replayed recorded actions must track the
   recorded state (a wrong rot6d convention shows as 15–102° error).
7. **Rollout loop (gymnasium 1.0 islands):** `verify_rollout_dexjoco.py` → `VERIFY OVERALL PASS`.
8. **Open-loop MSE** on a trained checkpoint: curves must track, never flat.
9. **Closed-loop**: final checkpoint first as a discriminator, then sweep.

---

## 2. Do not overwrite existing results

Read-only unless deliberately redoing a phase:
```
datasets/robocasa_gr1_tabletop/  39G   datasets/dexjoco/      11G   datasets/dexmimicgen/ 2.9G
ckpt_archive/checkpoint-22000    24G   ckpt_archive_dexmg/   215G   train_dexjoco_<task>/ 47G each
checkpoints/GR00T-N1.7-LIBERO/  6.5G   results/                     (all logs, videos, run logs)
```
**Naming convention for anything new:** suffix every path with the benchmark/task
(`train_dexjoco_<task>/`, `results/<benchmark>/`). `/scr` is shared and was at 94% (1.7 T free)
on 2026-09-22 — check before starting anything that writes hundreds of GB.

Checkpoints are **hardlinked** between `train_*` and `ckpt_archive*`, so `rm` from one location
frees **zero** bytes. Delete from both; `stat -c %h` tells you (links=1 means archive-only).

---

## 3. Results so far (all on 1× H200)

| Benchmark | Setup | Result | Reference |
| --- | --- | --- | --- |
| LIBERO-10 | NVIDIA's released checkpoint, closed-loop | **189/202 = 93.56%** | 94.35% published |
| RoboCasa GR1 | self-finetune, 3 tasks, 22K steps, 14 h | **34/60 = 56.7%** (step 22000) | 68.3% (NVIDIA: 60K steps, 8 GPUs, 24 tasks) |
| DexMimicGen GR-1 | 3 tasks, 17.5K steps, 11 h | Pouring 35%, Coffee 0% (ckpt 17500) | 71.6% / 79.4% (GR00T-N1 @100 demos) |
| DexJoCo single-arm | per-task, 7.5K steps × batch 128, ~5.2 h each | see `ablation_reports/baseline_results.md` | GR00T-N1.5 / pi0.5 / DP-T per task |

Full detail: `results/stage1_run_log.md`, `results/stage2_run_log.md`,
`results/dexmimicgen/run_log.md`, and `Isaac-GR00T/ablation_reports/baseline_results.md`
(regenerate with `make_ablation_report.py`).

---

## 4. Bugs hit and how they were fixed

RoboCasa's cause was a **~10-month version skew**: the dataset was last updated 2025-10-08,
repo `main` was pushed 2026-08-20. Both escape routes are dead ends — tag `n1.7-release` has
*no* RoboCasa GR1 files (added later by `626af89`), and the dataset has no newer revision.
Staying on `main` with truthful metadata corrections was the only viable path.

### 4.1 `initial_actions.npz` — pickle rejected
Ships in the pre-2026-05 pickle format that `gr00t/utils/initial_actions.py` deliberately
refuses to load (ACE risk on downloaded files). **Fix:** move it aside (`→ .stale-pickle`).
Nothing in `gr00t/{eval,model,policy}` reads it back.

### 4.2 `KeyError: 'observation.state'` — dtype `"object"`
`meta/info.json` declares `observation.state`/`action` as `"object"`. In `gr00t/data/stats.py`,
`lowdim_features` keeps only `"float" in dtype`, then **deletes** every stats entry outside that
set — removing `observation.state`, which the loader then requires.
**Fix:** rewrite the two dtypes to `float64` — truthful, since the parquet stores
`list<element: double>` length 44. That delete loop is absent at `n1.7-release` (arrived in `4c0662f`).

### 4.3 The trainer corrupts the dataset in place
It writes its stats cache **into the dataset directory**, so a crashed run poisons the next
(observed: `stats.json` 16,737 → 986 bytes). **Fix:** the `prep_*` scripts are idempotent, keep
`.orig` backups and pristine snapshots. Run after every crash. (Stats are fingerprinted by
dtype+shape, so a *shape* change does force a correct recompute.)

### 4.4 HF rate limiting (1000 API req / 5 min)
Breaks bulk download *and model resolution at training launch*. **`HF_HUB_OFFLINE=1` does NOT
help** — it fails harder with `OfflineModeIsEnabled` because the loader needs a live API call.
**Fix:** never train while a bulk download runs; use the retry+backoff loop in `fetch_*.sh`.

### 4.5 `setup_*.sh` exits 1 but the install is fine
Only the final EGL smoke test fails, because robosuite's `egl_context.py` parses this machine's
*empty* `CUDA_VISIBLE_DEVICES`. **Fix:** ignore the exit code; re-verify EGL inside the pane.

### 4.6 `--save-only-model` blocks resuming
`check_resume_compatibility` rejects `save_only_model=True` + `resume_from_checkpoint=True`.
Decide up front: 12 GB weights-only checkpoints **or** the ability to extend a run.

### 4.7 `--save_total_limit 5` deletes early checkpoints
**Fix:** `archive_ckpts.sh` hardlinks each checkpoint into an archive once it has been quiet
60 s (`links=2`, zero extra disk on ZFS).

### 4.8 Port collisions
5555 (the harness default) is held by another user. Check the port is free, bind `127.0.0.1`.

### 4.9 `nvidia-smi -i <physical_idx>` fails inside the slurm pane
Inside the allocation only the owned GPU is visible, as **index 0**. Drop `-i` inside the pane;
use physical indices only from outside.

### 4.10 `open_loop_eval.py --save-plot-path`
It is a literal **filename** passed to `savefig` (not a directory), and it does **not**
disambiguate trajectories despite a comment claiming otherwise. Dots in the path (e.g. task dirs
named `gr1_full_upper_body.Pouring`) make matplotlib read the suffix as an image format and crash.
One trajectory per invocation, dot-free filenames.

### 4.11 DexJoCo `hammer_nail` renders pure black
If its env is created **after another DexJoCo env was closed in the same process**, every frame
is black (mean 0.0) and nothing warns. Alone in a process it renders fine.
**Fix:** one env per process (rollout workers already do this) + the wrapper raises on black frames.

### 4.12 Trainer losses are printed unflushed
Through a pipe they arrive in bursts or only at exit. **Fix:** `export PYTHONUNBUFFERED=1`.

### 4.13 Video decode is the training bottleneck for 640×640 data
DexJoCo (2 cams @640, 30 fps) ran at ~9 samples/s with the default 4 dataloader workers;
**32 workers → ~80–110 samples/s** (~250 GB RSS against the job's 600 GB). Scale
`DATALOADER_NUM_WORKERS` to the allocation, not the default.

### 4.14 Policy inference collapses when training shares the GPU
`get_action` took **5.7 s** per call while a training job used the same GPU, vs **141 ms** idle
(40×). Never benchmark or run closed-loop eval concurrently with training.

---

## 5. Calibration notes (mistakes, recorded so they are not repeated)

1. **Short throughput probes underestimate.** 20-step probes were 3× low; even a **250-step**
   probe was 22% low (183.9 vs 225.2 samples/s actual). A matched prior run beats a short probe.
2. **Training loss is a poor proxy for task success.** RoboCasa loss plateaued ~12K while
   success kept climbing and was still rising at the final step. Do not early-stop on loss.
3. **Do not assume few-task finetunes overfit early** — evaluate the curve.
4. **Evaluate the final checkpoint first** when a sweep looks broken; it separates "bad harness"
   from "bad early checkpoint" in one run.
5. **Run-to-run variance is real.** Same checkpoint/args/seed gave 65% and 60% (parallel-env
   nondeterminism). At n=20–25 the 95% CI is ±20 points — quote intervals, never tune into them.
6. **Exit codes lie.** `hf download` exited 0 having fetched 1 of 3 tasks; only a per-task file
   inventory caught it. Verify the artifact, not the return code.

---

## 6. Starting a new robot / dataset — checklist

1. **Pick the embodiment tag** (`gr00t/data/embodiment_tags.py`). A tag existing ≠ a sim
   harness existing. Custom robots → `NEW_EMBODIMENT` + `--modality-config-path`.
2. **Check for a sim harness** under `gr00t/eval/sim/`. None → you are writing a gym wrapper
   plus two hooks (`env_utils.py`, `get_gym_env()`), and a new venv island.
3. **Inspect `meta/info.json` and `modality.json` before downloading tens of GB** — dtypes
   (§4.2), LeRobot version (v3.0 needs `convert_v3_to_v2.py`), and whether `modality.json`
   exists at all.
4. **Check the action rotation representation.** Absolute rotvec near ±π wraps by 2π; GR00T
   regresses ABSOLUTE actions raw. Convert to rot6d (§8) and verify by round-trip.
5. **Ask Mrunal before pulling**, stating size and destination.
6. **Prep → short smoke run → verification ladder (§1.8) → full run.**
7. **Log the exact commit SHAs** of every repo into the run log.

---

## 7. DexMimicGen phase (2026-09-20/21) — paused

Run log: `results/dexmimicgen/run_log.md`. 3 GR-1 tasks, 17.5K steps, open-loop gate passed;
closed-loop ckpt-17500: Pouring 7/20, Coffee 0/20.
- **NVIDIA's X-Embodiment DexMimicGen data is NOT DexMimicGen's own release.** NVIDIA
  re-generated/re-rendered it with an unreleased internal sim (GitHub #26/#147/#210). CanSort's
  `ego_view` camera is undefined in any public source; Pouring episode lengths don't even overlap
  the official demos. Coffee/Pouring `front_view` == DexMimicGen `agentview` (pixel MAE 2.4/4.7).
- Its episodes list `[instruction, "valid"]` and GR00T's loader does
  `random.choice(episode["tasks"])` → **~50% of samples trained on the literal word "valid"**.
- Data was exported with RoboCasa's exporter → reuse `make_key_converter` /
  `gather_robot_observations`. Hand **state** is reversed, hand **action** is not.

## 8. DexJoCo phase (2026-09-21/22) — per-task GR00T N1.7, 6 single-arm tasks

Plan: `~/.claude/plans/dexjoco-plan.md`. Data in `datasets/dexjoco/dexjoco_lerobot_datasets/`
(v2.1 converted; originals kept as `<task>_v3.0/`, pre-rot6d actions in `<task>/data_rotvec_orig/`).
- **Rotation fix (the important one).** Hand orientation sits near 180°, so absolute rotvec
  targets wrap by 2π 2–5×/episode while the hand barely moves. Actions are rewritten to
  `[xyz, rot6d(first two matrix ROWS), hand]` = 25 dims by `prep_dexjoco.py`.
  Relative EEF actions are impossible here (GR00T needs the state in the action's format/dim;
  state is quat, action rot6d) → **ABSOLUTE**.
- **`[ORIENT]` instrumentation.** Every run logs pre-flight, stats, and an in-training hook
  (installed by importing the modality config, inherited by forked dataloader workers).
  `audit_orient.sh <log>` must PASS; **a missing heartbeat means the hook never ran = FAIL**.
  Sanity check that worked: per-task "jump" counts matched those predicted from each dataset's
  known frame-0 recording glitches (414 vs 408, 91 vs 96, 2965 vs 2990, 240 vs 242, 201 vs 205).
- **Recording artifacts in the data:** a few episodes begin with a placeholder identity-rotation
  action (0.05% of frames); click_mouse also has 2 mid-episode glitches. Left as recorded.
- click_mouse needs DexJoCo's **30 fixed "align with dataset" steps** after reset (in the wrapper).
- Per-task budget matches their pi0.5 recipe by samples: 7,500 steps × batch 128 = 960K
  (theirs: 30K × 32), 30-step action chunk, `--save-only-model` (3 × 12 GB checkpoints/task).
- Eval protocol: 25 eps/task screening, `n_envs=4`, seed 0, rand-obj, env-owned step limit
  (1000/1200), `n_action_steps=8`. Videos are the two policy-input views side by side;
  `_s1` = success, `_s0` = failure.
