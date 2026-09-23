#!/usr/bin/env bash
# DexMimicGen eval island for GR00T closed-loop rollouts (GR-1 tasks).
#
# Deliberately mirrors ../robocasa-gr1-tabletop-tasks/setup_RoboCasaGR1TabletopTasks.sh
# with the SAME pins (robosuite v1.5.1, mujoco 3.2.6, numpy 1.26.4, robocasa-gr1 @4840e67):
# NVIDIA exported the DexMimicGen LeRobot data with RoboCasa's GR00T exporter
# (GR1ArmsOnlyKeyConverter / GR1FixedLowerBodyKeyConverter), so matching its
# versions is the best available proxy for the data-generation physics/rendering.
#
# robocasa-gr1-tabletop-tasks is installed editable ONLY for its key converters
# and gather_robot_observations; its assets already exist on disk from the
# RoboCasa build, so no asset download. robomimic is NOT needed: dexmimicgen's
# envs import only robosuite.
set -euxo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_REPO="$SCRIPT_DIR/../../../.."
RC_REPO="$PROJECT_REPO/external_dependencies/robocasa-gr1-tabletop-tasks"
DEXMG_REPO="${DEXMG_REPO:-/scr/mrunal/dex/dex_ws/dexmimicgen}"
UV_ENV="$SCRIPT_DIR/dexmg_uv"

test "$(git -C "$RC_REPO" rev-parse HEAD)" = "4840e671596f93ca03651524b9f72ffb1aadfeff"
test -f "$DEXMG_REPO/setup.py"

rm -rf "$UV_ENV"; mkdir -p "$UV_ENV"
uv venv "$UV_ENV/.venv" --python 3.12
source "$UV_ENV/.venv/bin/activate"
uv pip install setuptools wheel
uv pip install torch==2.9.0 torchvision==0.24.0
uv pip install "git+https://github.com/ARISE-Initiative/robosuite.git@v1.5.1"
uv pip install -e "$RC_REPO" --config-settings editable_mode=compat
# --no-deps: dexmimicgen pins numpy==1.23.3, which would fight numpy 1.26.4
uv pip install --no-deps -e "$DEXMG_REPO"
uv pip install h5py imageio termcolor
uv pip install gymnasium==0.29.1 pydantic av==15.0.0 zmq transformers==4.57.3 msgpack==1.1.0 msgpack-numpy==0.4.8 tyro
uv pip install numpy==1.26.4 mujoco==3.2.6
python -c "import sysconfig, pathlib; pathlib.Path(sysconfig.get_path('purelib'), 'gr00t.pth').write_text(pathlib.Path('$PROJECT_REPO').resolve().as_posix() + '\n')"
python - <<'PY'
import robosuite, mujoco, numpy, dexmimicgen
import robocasa.models.robots as R
print("Imports OK: robosuite", robosuite.__version__, "mujoco", mujoco.__version__,
      "numpy", numpy.__version__, "dexmimicgen", dexmimicgen.__version__)
print("key converters:", R.make_key_converter("GR1ArmsOnly").__name__,
      R.make_key_converter("GR1FixedLowerBody").__name__)
PY
