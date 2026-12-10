"""GR00T gymnasium wrapper for DexJoCo single-arm tasks (Franka + Allegro), closed-loop eval.

Mirrors DexJoCo's own OpenPI client (dexjoco/dexjoco_openpi_client/dexjoco_openpi_env.py)
so the policy sees the same observations the published baselines saw:
  * env built via CONFIG_MAPPING[task]().get_environment(policy_mode=True, render_mode=
    "rgb_array", randomize=False, seed, randomize_dynamics=False) -- their rand_obj defaults;
  * cameras + prompt from configs/rand_obj/<task>.yaml (`camera_mapping`, `prompt`);
  * proprio = env state[:23] = [xyz, quat (scalar-first), hand(16)];
  * click_mouse: 30 fixed "align with dataset" steps after reset, exactly as their eval does;
  * success = info["succeed"]; the env terminates itself at success or its step limit.

Differences from their client, on purpose:
  * Images are passed at native 640x640 (as recorded in the training videos) so GR00T's own
    processor resizes train and eval frames identically; their client resized to 224 for pi0.5.
  * Actions arrive as [xyz, rot6d, hand] (the rotvec->rot6d fix, see
    /scr/mrunal/dex/orient_check_dexjoco.py). rot6d = first two ROWS of the rotation matrix
    (GR00T convention); converted here via Gram-Schmidt -> matrix -> scalar-first quaternion.
    The raw rot6d orthonormality error is logged per episode as [ORIENT][EVAL].
State format (`state_format` kwarg):
  * "quat"  (default, env ids `dexjoco/<task>`): state.eef = [xyz, quat scalar-first] (7).
  * "rot6d" (env ids `dexjoco/<task>_rel`): state.eef = [xyz, rot6d first two ROWS] (9), built
    exactly as /scr/mrunal/dex/prep_dexjoco_rel.py builds the <task>_rel training data. Needed
    for GR00T's RELATIVE wrist actions (reference state must share the action's format).
Per-episode seeding (DexJoCo ignores env.reset(seed); the wrapper seeds the global np.random /
random that its scene sampling uses): reset(seed=s) sets this worker's base seed; every later reset() without a
seed (vector-env autoreset) uses base + SEED_STRIDE*k for the k-th episode, so episode k of
worker i always gets scene seed (seed + i + SEED_STRIDE*k) regardless of the policy. Logged as
[SEED] lines. rollout_policy.py --paired-episodes keeps exactly the first K episodes per worker.
Language is emitted as `annotation.human.coarse_action`, which Gr00tSimPolicyWrapper maps onto
the model's `task` key (MultiStepWrapper only carries video/state/annotation-prefixed keys).
"""

import os
import pathlib
import random

import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import register
import numpy as np
from scipy.spatial.transform import Rotation as R
import yaml

from dexjoco.tasks import CONFIG_MAPPING

DEXJOCO_REPO = pathlib.Path(os.environ.get("DEXJOCO_REPO", "/scr/mrunal/dex/dex_ws/dexjoco"))
TASKS = ["water_plant", "hammer_nail", "click_mouse", "pick_bucket", "fold_glasses", "pinch_tongs"]
# Per-task step limits hard-coded in dexjoco/sim/envs/panda_<task>_env.py (env terminates there).
MAX_EPISODE_STEPS = {"water_plant": 1000, "hammer_nail": 1000, "pinch_tongs": 1000,
                     "click_mouse": 1200, "pick_bucket": 1200, "fold_glasses": 1200}
# Verbatim from dexjoco_openpi_client/eval_dexjoco_openpi.py ("Align with dataset"), in the
# client's [xyz, rotvec, hand] format.
CLICK_MOUSE_ALIGN_ROTVEC = np.array([
    -4.4294e-01, 1.3729e-06, 1.5170e00,
    -3.14156462e00, -6.91584035e-05, -1.40317984e-03,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0.263, 0, 0, 0,
])
LANG_KEY = "annotation.human.coarse_action"
SEED_STRIDE = 1000  # per-worker episode stride; must stay > n_envs
LANG_CHARSET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.\n\t[]{}()!?'_:"


def quat_wxyz_to_rot6d(q: np.ndarray) -> np.ndarray:
    """scalar-first quat -> rot6d (first two matrix ROWS); same math as prep_dexjoco_rel.py."""
    q = np.asarray(q, dtype=np.float64)
    return R.from_quat(q[[1, 2, 3, 0]]).as_matrix()[:2, :].reshape(6)


def rot6d_to_quat(r6: np.ndarray) -> tuple[np.ndarray, float]:
    """rot6d (first two matrix rows) -> scalar-first quat; also returns orthonormality error."""
    rows = np.asarray(r6, dtype=np.float64).reshape(2, 3)
    err = max(abs(np.linalg.norm(rows[0]) - 1), abs(np.linalg.norm(rows[1]) - 1),
              abs(float(rows[0] @ rows[1])))
    r1 = rows[0] / np.linalg.norm(rows[0])
    r2 = rows[1] - (r1 @ rows[1]) * r1
    r2 = r2 / np.linalg.norm(r2)
    M = np.stack([r1, r2, np.cross(r1, r2)])
    return R.from_matrix(M).as_quat(scalar_first=True), float(err)


class GrootDexJoCoEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, task: str, enable_render: bool = True, seed: int = 0,
                 state_format: str = "quat", **kwargs):
        assert state_format in ("quat", "rot6d"), state_format
        self.state_format = state_format
        self._seed_base = None
        self._seed_k = 0
        cfg = yaml.safe_load((DEXJOCO_REPO / "configs/rand_obj" / f"{task}.yaml").read_text())
        self.task = task
        self.camera_mapping = cfg["camera_mapping"]  # {"base": env cam, "wrist": env cam}
        self.prompt = cfg["prompt"]
        self.env = CONFIG_MAPPING[task]().get_environment(
            policy_mode=True, render_mode="rgb_array", randomize=False, seed=seed,
            randomize_dynamics=False)
        self._last_frame = None
        self._ortho = []
        self._episode = -1

        obs = self._to_groot(self._reset_env(seed=seed))
        self.observation_space = spaces.Dict({
            **{k: spaces.Box(0, 255, shape=obs[k].shape, dtype=np.uint8)
               for k in obs if k.startswith("video.")},
            "state.eef": spaces.Box(-np.inf, np.inf, shape=obs["state.eef"].shape, dtype=np.float32),
            "state.hand": spaces.Box(-np.inf, np.inf, shape=(16,), dtype=np.float32),
            LANG_KEY: spaces.Text(max_length=256, charset=LANG_CHARSET),
        })
        self.action_space = spaces.Dict({
            "action.eef": spaces.Box(-np.inf, np.inf, shape=(9,), dtype=np.float32),
            "action.hand": spaces.Box(-np.inf, np.inf, shape=(16,), dtype=np.float32),
        })

    def _reset_env(self, seed=None):
        # DexJoCo envs IGNORE reset(seed=...): scene randomization (object poses, table height)
        # draws from the GLOBAL np.random / random state, which they seed only once, in the
        # constructor. Verified 2026-12-07: fresh processes reset with seeds 7, 1007, 2007 all
        # rendered the identical first scene. So seed the globals here (this process runs only
        # this env) to make a scene seed actually select the scene.
        if seed is not None:
            np.random.seed(int(seed))
            random.seed(int(seed))
        obs, _ = self.env.reset(seed=seed)
        if self.task == "click_mouse":
            a = CLICK_MOUSE_ALIGN_ROTVEC
            env_a = np.concatenate([a[:3], R.from_rotvec(a[3:6]).as_quat(scalar_first=True), a[6:22]])
            for _ in range(30):
                obs, *_ = self.env.step(env_a)
        return obs

    def _to_groot(self, obs: dict) -> dict:
        s = np.asarray(obs["state"][:23], dtype=np.float32)
        out = {f"video.{k}": np.ascontiguousarray(obs[v]).astype(np.uint8)
               for k, v in self.camera_mapping.items()}
        # Fail fast on black frames. Verified failure mode: a hammer_nail env created after
        # another DexJoCo env was closed in the same process renders pure black (mean 0.0)
        # for every frame, silently; alone in its process it renders correctly. Rollout
        # workers build one env per process, but never let black frames reach the policy.
        for k, img in out.items():
            if img.mean() < 1.0:
                raise RuntimeError(
                    f"[DexJoCo] {self.task} camera '{k}' rendered an all-black frame "
                    f"(mean {img.mean():.2f}); renderer/EGL context is broken -- create one "
                    f"DexJoCo env per process.")
        if self.state_format == "rot6d":
            out["state.eef"] = np.concatenate([s[:3], quat_wxyz_to_rot6d(s[3:7])]).astype(np.float32)
        else:
            out["state.eef"] = s[:7]
        out["state.hand"] = s[7:23]
        out[LANG_KEY] = self.prompt
        self._last_frame = out["video.base"]
        return out

    def _log_orient(self):
        if self._ortho:
            e = np.array(self._ortho)
            print(f"[ORIENT][EVAL] task={self.task} episode={self._episode} steps={len(e)} "
                  f"rot6d_ortho_err_mean={e.mean():.2e} max={e.max():.2e}", flush=True)
        self._ortho = []

    def reset(self, seed=None, options=None):
        self._log_orient()
        self._episode += 1
        if seed is not None:
            self._seed_base, self._seed_k = int(seed), 0
        elif self._seed_base is not None:
            self._seed_k += 1
            seed = self._seed_base + SEED_STRIDE * self._seed_k
        if seed is not None:
            print(f"[SEED] task={self.task} base={self._seed_base} k={self._seed_k} seed={seed}",
                  flush=True)
        return self._to_groot(self._reset_env(seed=seed)), {"success": False}

    def step(self, action: dict):
        eef = np.asarray(action["action.eef"], dtype=np.float64)
        hand = np.asarray(action["action.hand"], dtype=np.float64)
        quat, err = rot6d_to_quat(eef[3:9])
        self._ortho.append(err)
        obs, reward, terminated, truncated, info = self.env.step(
            np.concatenate([eef[:3], quat, hand]))
        info = dict(info)
        info["success"] = bool(info.get("succeed", False))
        return self._to_groot(obs), reward, terminated, truncated, info

    def render(self):
        return self._last_frame

    def close(self):
        self._log_orient()
        self.env.close()


for _task in TASKS:
    register(
        id=f"dexjoco/{_task}",
        entry_point="gr00t.eval.sim.DexJoCo.gymnasium_groot:GrootDexJoCoEnv",
        kwargs={"task": _task},
    )
    register(
        id=f"dexjoco/{_task}_rel",
        entry_point="gr00t.eval.sim.DexJoCo.gymnasium_groot:GrootDexJoCoEnv",
        kwargs={"task": _task, "state_format": "rot6d"},
    )
