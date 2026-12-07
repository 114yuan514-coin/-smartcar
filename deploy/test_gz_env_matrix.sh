#!/usr/bin/env bash
# =====================================================================
# Modern Gazebo 10.7 多变量复杂环境稳定性压测矩阵 (deploy/test_gz_env_matrix.sh)
# 覆盖：正午晴天 / 斜逆光强反光 / 阴天低照度 / 夕阳长阴影 / 锥桶偏移 / 左右车位 / 保底+冲刺
# =====================================================================
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${PROJECT_ROOT}"

run_case() {
  local title="$1"
  local cfg="$2"
  local blk="$3"
  local sun="$4"
  local jit="$5"
  echo "========================================================================"
  echo "[变量环境压测] ${title} | cfg=${cfg} | blocked=${blk} | sun=${sun} | jitter=${jit}m"
  bash deploy/test_gz_full_race.sh "${cfg}" "${blk}" "${sun}" "${jit}"
  sleep 1.0
}

run_case "1/6 冲刺档·正午晴天硬树影 (LEFT)"         configs/config_gazebo_sprint_sunny.json LEFT  sunny  0.00
run_case "2/6 冲刺档·斜逆光强反光+锥桶偏移 (RIGHT)"  configs/config_gazebo_sprint_sunny.json RIGHT glare  0.04
run_case "3/6 冲刺档·阴天低照度+锥桶偏移 (LEFT)"     configs/config_gazebo_sprint_sunny.json LEFT  cloudy 0.04
run_case "4/6 冲刺档·夕阳斜射长阴影 (RIGHT)"         configs/config_gazebo_sprint_sunny.json RIGHT sunset 0.03
run_case "5/6 保底档·斜逆光强反光 (LEFT)"            configs/config_gazebo_sunny.json        LEFT  glare  0.04
run_case "6/6 保底档·夕阳斜射长阴影 (RIGHT)"         configs/config_gazebo_sunny.json        RIGHT sunset 0.04

echo "========================================================================"
echo "[PASS] Gazebo 6 场多变量复杂环境矩阵全部严苛达标！"
echo "========================================================================"
