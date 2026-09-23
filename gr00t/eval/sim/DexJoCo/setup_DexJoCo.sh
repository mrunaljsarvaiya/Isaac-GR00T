#!/usr/bin/env bash
# DexJoCo eval island for GR00T closed-loop rollouts (Franka + Allegro, single-arm tasks).
# Python 3.11: dexjoco declares requires-python <3.12. GR00T's rollout/client path has no
# 3.12-only syntax (checked with py_compile) and is exposed via a .pth, not pip-installed.
# gymnasium 1.0.0 (dexjoco's pin, REQUIRED): dexjoco/sim/rendering.py passes width/height
# to gymnasium's MujocoRenderer, which only exists in >=1.0 (fails on 0.29.1). Every other
# GR00T sim island uses 0.29.1; gr00t/eval/rollout_policy.py documents handling for both
# autoreset layouts (_macro_step_env_steps). That >=1.0 path is verified with a scripted
# policy before any real eval (see /scr/mrunal/dex/verify_rollout_dexjoco.py).
# dexjoco is still installed --no-deps and its dependencies listed explicitly.
set -euxo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_REPO="$SCRIPT_DIR/../../../.."
DEXJOCO_REPO="${DEXJOCO_REPO:-/scr/mrunal/dex/dex_ws/dexjoco}"
UV_ENV="$SCRIPT_DIR/dexjoco_uv"
test -f "$DEXJOCO_REPO/dexjoco/pyproject.toml"
rm -rf "$UV_ENV"; mkdir -p "$UV_ENV"
uv venv "$UV_ENV/.venv" --python 3.11
source "$UV_ENV/.venv/bin/activate"
uv pip install setuptools wheel hatchling
uv pip install torch==2.9.0 torchvision==0.24.0
uv pip install --no-deps -e "$DEXJOCO_REPO/dexjoco"
uv pip install absl-py dm-robotics-transformations glfw mujoco==3.4.0 numcodecs numpy==1.26.4 scipy \
  "zarr<3" opencv-python tqdm "imageio[ffmpeg]" pyyaml tyro
uv pip install gymnasium==1.0.0 pydantic av==15.0.0 zmq transformers==4.57.3 msgpack==1.1.0 msgpack-numpy==0.4.8
uv pip install numpy==1.26.4 mujoco==3.4.0
python -c "import sysconfig, pathlib; pathlib.Path(sysconfig.get_path('purelib'), 'gr00t.pth').write_text(pathlib.Path('$PROJECT_REPO').resolve().as_posix() + '\n')"
python - <<'PY'
import gymnasium, mujoco, numpy, scipy
from dexjoco.tasks import CONFIG_MAPPING
import gr00t.eval.rollout_policy  # GR00T client path under py3.11
print("Imports OK: gymnasium", gymnasium.__version__, "mujoco", mujoco.__version__, "numpy", numpy.__version__)
print("tasks:", sorted(CONFIG_MAPPING))
PY
