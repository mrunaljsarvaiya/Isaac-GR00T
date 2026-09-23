"""GR00T gymnasium wrapper for DexMimicGen GR-1 tasks (closed-loop eval).

Pairs with the X-Embodiment-Sim DexMimicGen data (nvidia/PhysicalAI-Robotics-GR00T-
X-Embodiment-Sim), which NVIDIA exported with RoboCasa's GR00T exporter. To stay
byte-compatible with that exporter we IMPORT its mapping functions rather than
reimplement them -- in particular hand *state* is unformat_gripper_space(...)[::-1]
(reversed) while hand *action* is not, which is only self-consistent if eval
matches the exporter exactly:
  * robocasa.models.robots.make_key_converter / gather_robot_observations
  * robocasa.utils.gym_utils.gymnasium_groot.GrootRoboCasaEnv.process_img
and the exporter's GR-1 controller setup (BASIC, absolute joint positions) from
robocasa/utils/gym_utils/gymnasium_basic.py.

Scope: Coffee and Pouring only (GR1FixedLowerBody). Their training camera
("front_view") is DexMimicGen's own `agentview`, used exactly as DexMimicGen
defines it (1280x800 render, vertical flip, pad-to-square, 256x256) -- verified
against dataset frames at pixel MAE 2.4 / 4.7 vs a ~2.2 noise floor. CanSort is
excluded: its "ego_view" was re-rendered by NVIDIA with a camera that is not
defined in any public DexMimicGen, RoboCasa or Isaac-GR00T source.

Gaps filled relative to the model's outputs:
  * neck: the model does not predict it (not in the modality config); the data's
    neck is near-constant (std ~0.01, action ~= state), so we hold its current value.
  * language: emitted as `annotation.human.coarse_action`, which
    Gr00tSimPolicyWrapper maps onto the model's `task` key. MultiStepWrapper only
    carries obs keys prefixed video/state/annotation, so a bare `task` key would break.
"""

from typing import Any

import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import register
import numpy as np
import robosuite
from robosuite.controllers import load_composite_controller_config

import dexmimicgen  # noqa: F401  (registers the TwoArm* robosuite envs)
from robocasa.models.robots import gather_robot_observations, make_key_converter
from robocasa.utils.gym_utils.gymnasium_groot import GrootRoboCasaEnv


# Instructions are the exact tasks.jsonl strings the model was trained on.
TASKS = {
    "Coffee": dict(
        env="TwoArmCoffee",
        robot="GR1FixedLowerBody",
        instruction="insert the coffee pod into the coffee machine and close the lid",
    ),
    "Pouring": dict(
        env="TwoArmPouring",
        robot="GR1FixedLowerBody",
        instruction="pick the cup and pour the ball into the bowl, "
        "then pick the bowl and place it on the pad",
    ),
}

# "ego_view" is the SLOT name used at training (see dexmg_gr1_config.py); for these
# two tasks it carries observation.images.front_view == DexMimicGen's agentview.
VIDEO_KEY = "video.ego_view"
LANG_KEY = "annotation.human.coarse_action"
MODEL_KEYS = ["left_arm", "right_arm", "left_hand", "right_hand", "waist"]
BODY_OR_HAND = {"left_arm": "body", "right_arm": "body", "left_hand": "hand",
                "right_hand": "hand", "waist": "body"}
IMG_RES = (256, 256)
LANG_CHARSET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.\n\t[]{}()!?'_:"


class GrootDexMGEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, task: str, enable_render: bool = True, **kwargs: Any):
        cfg = TASKS[task]
        self.task = task
        self.instruction = cfg["instruction"]
        self.key_converter = make_key_converter(cfg["robot"])
        _, cams, width, height = self.key_converter.get_camera_config()
        self.camera = cams[0]

        # Exporter's GR-1 controller setup (gymnasium_basic.RoboCasaEnv.__init__).
        controller = load_composite_controller_config(controller=None, robot=cfg["robot"])
        controller["type"] = "BASIC"
        controller["composite_controller_specific_configs"] = {}
        controller["control_delta"] = False

        self.env = robosuite.make(
            cfg["env"],
            robots=[cfg["robot"]],
            controller_configs=controller,
            camera_names=cams,
            camera_widths=width,
            camera_heights=height,
            has_renderer=False,
            has_offscreen_renderer=enable_render,
            ignore_done=True,
            use_object_obs=True,
            use_camera_obs=enable_render,
            camera_depths=False,
            reward_shaping=False,
        )
        self.enable_render = enable_render
        self._neck = None
        self._last_frame = None

        obs = self._to_groot(self.env.reset())
        self.observation_space = spaces.Dict(
            {
                VIDEO_KEY: spaces.Box(0, 255, shape=(*IMG_RES, 3), dtype=np.uint8),
                **{
                    f"state.{k}": spaces.Box(-np.inf, np.inf, shape=obs[f"state.{k}"].shape,
                                             dtype=np.float32)
                    for k in MODEL_KEYS
                },
                LANG_KEY: spaces.Text(max_length=256, charset=LANG_CHARSET),
            }
        )
        self.action_space = spaces.Dict(
            {
                f"action.{k}": spaces.Box(-np.inf, np.inf, shape=obs[f"state.{k}"].shape,
                                          dtype=np.float32)
                for k in MODEL_KEYS
            }
        )

    def _to_groot(self, raw_obs: dict) -> dict:
        mapped = self.key_converter.map_obs(gather_robot_observations(self.env))
        self._neck = np.asarray(mapped["body.neck"], dtype=np.float64)
        obs = {
            f"state.{k}": np.asarray(mapped[f"{BODY_OR_HAND[k]}.{k}"], dtype=np.float32)
            for k in MODEL_KEYS
        }
        if self.enable_render:
            # robosuite renders upside down (OpenGL); the exporter flips, then pads/resizes.
            img = np.ascontiguousarray(raw_obs[f"{self.camera}_image"][::-1])
            frame = GrootRoboCasaEnv.process_img(img)
        else:
            frame = np.zeros((*IMG_RES, 3), dtype=np.uint8)
        self._last_frame = frame
        obs[VIDEO_KEY] = frame
        obs[LANG_KEY] = self.instruction
        return obs

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        obs = self._to_groot(self.env.reset())
        return obs, {"success": False}

    def step(self, action: dict):
        groot_action = {k: np.asarray(v, dtype=np.float64) for k, v in action.items()}
        groot_action["action.neck"] = self._neck  # hold: model does not predict neck
        per_part = self.key_converter.unmap_action(groot_action)

        # Assemble the flat robosuite action exactly as gymnasium_basic.RoboCasaEnv.step.
        env_action = []
        for robot in self.env.robots:
            cc = robot.composite_controller
            prefix = robot.robot_model.naming_prefix
            a = np.zeros(cc.action_limits[0].shape)
            for part_name in cc.part_controllers:
                start, end = cc._action_split_indexes[part_name]
                a[start:end] = per_part.pop(f"{prefix}{part_name}")
            env_action.append(a)
        assert not per_part, f"Unconsumed action parts: {list(per_part)}"

        raw_obs, reward, _, info = self.env.step(np.concatenate(env_action))
        obs = self._to_groot(raw_obs)
        info["success"] = bool(self.env._check_success())
        return obs, reward, False, False, info

    def render(self):
        return self._last_frame

    def close(self):
        self.env.close()


for _task in TASKS:
    register(
        id=f"dexmg_gr1/{_task}",
        entry_point="gr00t.eval.sim.DexMimicGen.gymnasium_groot:GrootDexMGEnv",
        kwargs={"task": _task},
    )
