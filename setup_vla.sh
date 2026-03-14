#!/usr/bin/env bash
# setup_vla.sh — install Python dependencies and build both packages
set -euo pipefail

echo "=== VLA Navigation — dependency installer ==="

WORKSPACE="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="${WORKSPACE}/.venv_vla"

# ---------- Python virtual environment ----------
echo ""
echo "--- Preparing virtual environment: ${VENV_DIR} ---"
if [ ! -d "${VENV_DIR}" ]; then
    if ! python3 -m venv "${VENV_DIR}"; then
        echo "Failed to create virtual environment. Install venv support with:" >&2
        echo "  sudo apt update && sudo apt install -y python3-venv" >&2
        exit 1
    fi
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip setuptools wheel

# ---------- Python deps (pip) ----------
echo ""
echo "--- Installing Python packages ---"
python -m pip install \
    torch torchvision \
    transformers \
    Pillow \
    numpy \
    open_clip_torch

echo ""
echo "--- Python packages installed ---"

# ---------- ROS 2 build ----------
echo ""
echo "--- Building ROS 2 packages in: ${WORKSPACE} ---"
cd "${WORKSPACE}"

# Source ROS 2 Jazzy if not already sourced
if [ -z "${AMENT_PREFIX_PATH:-}" ]; then
    if [ -f /opt/ros/jazzy/setup.bash ]; then
        # shellcheck disable=SC1091
        source /opt/ros/jazzy/setup.bash
    fi
fi

colcon build --symlink-install --paths . vla_navigation --packages-select local_planner vla_navigation

echo ""
echo "=== Build complete ==="
echo ""
echo "To use:"
echo "  source ${VENV_DIR}/bin/activate"
echo "  source install/setup.bash"
echo "  # DWA + VLA:"
echo "  ros2 launch vla_navigation vla_dwa_demo.launch.py"
echo "  # VFH + VLA:"
echo "  ros2 launch vla_navigation vla_vfh_demo.launch.py"
echo ""
echo "  # Send commands (in a new terminal after sourcing):"
echo "  ros2 run vla_navigation vla_commander"
echo "  # or single-shot:"
echo "  ros2 run vla_navigation vla_commander 'go to the blue cylinder'"
