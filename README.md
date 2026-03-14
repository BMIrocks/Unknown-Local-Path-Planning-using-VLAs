# Local Planner + VLA Navigation — ROS 2 Jazzy / TurtleBot3

Two classical local planners (DWA and VFH+) for TurtleBot3 Burger, extended with a Vision-Language-Action (VLA) navigation layer that lets you drive the robot using natural-language commands.

---

## Overview

| Package | Language | Purpose |
|---------|----------|---------|
| `local_planner` | C++ | DWA and VFH+ local planners |
| `vla_navigation` | Python | CLIP-based semantic navigation front-end |

The system is layered: natural-language commands are resolved to a goal pose by the VLA layer, which is then executed by whichever classical planner is active.

```
Natural-language command (/vla/command)
        │
        ▼
  VLA Nav Node  ──── CLIP + Semantic Map ────▶  /goal_pose
        │
        ▼
  DWA Planner  or  VFH+ Planner
        │
        ▼
    /cmd_vel  ──▶  TurtleBot3 Burger
```

---

## Planners

### DWA — Dynamic Window Approach

Samples a grid of (linear velocity, yaw rate) pairs inside a dynamic window bounded by the robot's acceleration limits, simulates each trajectory forward in time, and selects the one with minimum weighted cost.

**Cost function:** obstacle clearance · goal heading · forward speed · path alignment

**Key parameters** (`config/dwa_param.yaml`):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `PREDICT_TIME` | 3.0 s | Simulation horizon |
| `VELOCITY_SAMPLES` | 3 | Linear velocity samples |
| `YAWRATE_SAMPLES` | 20 | Angular velocity samples |
| `OBSTACLE_COST_GAIN` | 1.0 | Weight for obstacle avoidance |
| `TO_GOAL_COST_GAIN` | 0.8 | Weight for goal heading |
| `GOAL_THRESHOLD` | 0.3 m | Distance to consider goal reached |

---

### VFH+ — Vector Field Histogram Plus

Builds a polar obstacle density histogram from LiDAR data, thresholds it into free/blocked sectors, and steers toward the lowest-cost free valley.

**VFH+ enhancements over basic VFH:**
1. Obstacle enlargement by robot radius + safety clearance
2. Hysteresis thresholding (`tau_high` / `tau_low`) for a stable binary histogram
3. Masked polar histogram — sectors unreachable due to minimum turning radius are blocked
4. Three-component cost function (target direction · heading alignment · smoothness)
5. Wide/narrow valley distinction for adaptive candidate selection

**Key parameters** (`config/vfh_param.yaml`):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_sectors` | 72 | Angular resolution (5°/sector) |
| `threshold_high` | 0.20 | Hysteresis upper threshold |
| `threshold_low` | 0.10 | Hysteresis lower threshold |
| `max_obs_dist` | 1.5 m | Obstacle influence range |
| `mu1 / mu2 / mu3` | 5 / 2 / 2 | Cost weights |

---

## VLA Navigation Layer

The `vla_navigation` package adds language-conditioned navigation on top of either planner.

**Pipeline:**
1. Camera images are encoded as CLIP feature vectors and accumulated in a VLMaps-style 2D semantic grid.
2. A natural-language command arrives on `/vla/command`.
3. The command is classified and resolved:
   - Direct coordinates — `"go to (3, 2)"`
   - Relative movement — `"go forward 2 meters"`
   - Semantic query — `"go to the blue cylinder"`
4. CLIP grounding + LiDAR depth estimation produce a world-frame goal position.
5. A `PoseStamped` is published to `/goal_pose` for the active planner.

**Default model:** `openai/clip-vit-base-patch32` (~400 MB, CPU-compatible).

**Optional VLA bridges** (for richer scene understanding, GPU required):

| Bridge | Model | VRAM |
|--------|-------|------|
| `OpenVLABridge` | openvla-7b | ≥ 16 GB |
| `CogACTBridge` | CogACT-Base | ≥ 16 GB (bf16) |
| `OpenPIBridge` | π₀ / π₀-FAST | ≥ 8 GB |
| `OctoBridge` | octo-base-1.5 | ≥ 4 GB (JAX) |

---

## Requirements

- **ROS 2 Jazzy**
- **TurtleBot3** packages (`turtlebot3`, `turtlebot3_gazebo`, `turtlebot3_simulations`)
- **Gazebo** (via `ros_gz_bridge`)
- **Eigen3**
- **Python ≥ 3.10** with `torch`, `transformers`, `Pillow`, `numpy`, `open_clip_torch`

```bash
sudo apt install ros-jazzy-turtlebot3 ros-jazzy-turtlebot3-gazebo \
                 ros-jazzy-turtlebot3-simulations ros-jazzy-ros-gz-bridge \
                 libeigen3-dev
```

---

## Building

```bash
# Clone into your ROS 2 workspace src/
cd ~/ros2_ws
colcon build --packages-select local_planner vla_navigation
source install/setup.bash
```

Or use the provided setup script which also installs Python dependencies in a virtual environment:

```bash
bash setup_vla.sh
```

---

## Running

### VFH+ demo

```bash
export TURTLEBOT3_MODEL=burger
ros2 launch local_planner vfh_demo.launch.py
```

### DWA demo

```bash
export TURTLEBOT3_MODEL=burger
ros2 launch local_planner dwa_demo.launch.py
```

Both launch files start:
- TurtleBot3 in the Gazebo `turtlebot3_world`
- The selected planner node with its YAML config
- A `ros_gz_bridge` for `/cmd_vel`
- RViz2 with a pre-configured display

**Sending a goal from RViz2:** use the *2D Goal Pose* tool.

### VLA Navigation

```bash
# Start the VFH+ or DWA demo first, then:
ros2 run vla_navigation vla_nav_node

# Send a language command
ros2 topic pub /vla/command std_msgs/msg/String "data: 'go to the red box'"
```

Status feedback is published on `/vla/status`.

---

## ROS Topics

| Topic | Type | Direction | Description |
|-------|------|-----------|-------------|
| `/goal_pose` | `geometry_msgs/PoseStamped` | Input | Navigation goal |
| `/cmd_vel` | `geometry_msgs/Twist` | Output | Velocity command |
| `/scan` | `sensor_msgs/LaserScan` | Input | LiDAR data |
| `/odom` | `nav_msgs/Odometry` | Input | Robot odometry |
| `/vla/command` | `std_msgs/String` | Input | Natural-language command |
| `/vla/status` | `std_msgs/String` | Output | VLA node status |
| `~/candidate_trajectories` | `visualization_msgs/MarkerArray` | Output | DWA candidate trajectories (RViz) |
| `~/histogram` | `visualization_msgs/MarkerArray` | Output | VFH+ polar histogram (RViz) |

---

## Configuration

Config files are in `config/`:

| File | Description |
|------|-------------|
| `dwa_param.yaml` | DWA planner parameters |
| `vfh_param.yaml` | VFH+ planner parameters |
| `robot_param.yaml` | Robot physical parameters |
| `waffle_robot_param.yaml` | TurtleBot3 Waffle variant |
| `waffle_vfh_param.yaml` | VFH+ tuned for Waffle |

---

## License

BSD-3-Clause
