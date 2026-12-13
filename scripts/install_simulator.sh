#!/usr/bin/env bash
# Run from the repository root with uv and Git on PATH.
set -euo pipefail
case "${1:-}" in
    flight-landing) task=flight-bullet ;;
    navigation|cartpole|flight-bullet|manipulation|cpu) task=$1 ;;
    *) echo 'Usage: bash scripts/install_simulator.sh {navigation|cartpole|flight-bullet|flight-landing|manipulation|cpu}' >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
uv sync --locked --inexact
install=(uv pip install --python .venv/bin/python)
if [[ $task == navigation || $task == cpu ]]; then
    "${install[@]}" numpy==1.26.4 mpe2==1.2.0 gymnasium==1.4.0 pettingzoo==1.28.0 pygame-ce==2.5.8
fi
if [[ $task == cartpole || $task == flight-bullet || $task == cpu ]]; then
    if [[ $(uname -sm) == 'Darwin arm64' ]]; then
        "${install[@]}" pybullet-arm64==3.2.8
    else
        "${install[@]}" pybullet==3.2.7
    fi
    "${install[@]}" numpy==1.26.4 gymnasium==1.4.0
fi
if [[ $task == cartpole || $task == cpu ]]; then
    "${install[@]}" numpy==1.26.4 casadi==3.7.2 munch==4.0.0 pyyaml==6.0.3 imageio==2.37.2 dict-deep==4.1.2 termcolor==3.2.0
    "${install[@]}" --no-deps 'safe-control-gym @ git+https://github.com/utiasDSL/safe-control-gym.git@6b5391d014f36fdfa0f9d22d92c77387e5274308'
fi
if [[ $task == flight-bullet || $task == cpu ]]; then
    # The upstream envs package imports BetaAviary even when using CtrlAviary.
    "${install[@]}" transforms3d==0.4.2
    "${install[@]}" --no-deps 'gym-pybullet-drones @ git+https://github.com/utiasDSL/gym-pybullet-drones.git@781e4340fd1a83d643ae8f874b9ec0172d0a99d3'
fi
if [[ $task == manipulation || $task == cpu ]]; then
    "${install[@]}" numpy==1.26.4 robosuite==1.5.2 mujoco==3.3.7 opencv-python==4.11.0.86 numba==0.68.1
fi
