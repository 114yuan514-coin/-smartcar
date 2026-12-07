#!/usr/bin/env bash
# 一键打开 Modern Gazebo 10.7 3D 赛道窗口（终端 1 专用）
# 用法：~/gz_win [LEFT|RIGHT] [sunny|glare|cloudy|sunset] [cone_jitter]
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
BLOCKED="${1:-LEFT}"
SUN="${2:-sunny}"
JIT="${3:-0.0}"

set +u
source /opt/ros/lyrical/setup.bash
set -u

export QT_QPA_PLATFORM=xcb
export LIBGL_ALWAYS_SOFTWARE=1
export GZ_SIM_RESOURCE_PATH="${PROJECT_ROOT}/sim/models:${GZ_SIM_RESOURCE_PATH:-}"

cd "${PROJECT_ROOT}"
python3 sim/build_gz_world.py --blocked-slot "${BLOCKED}" --track-color red --sun-mode "${SUN}" --cone-jitter "${JIT}"
exec gz sim -r sim/worlds/smartcar_track_2026.sdf
