"""VLA + DWA Demo — Waffle with camera, CLIP grounding, and DWA planner."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    pkg_local_planner = get_package_share_directory("local_planner")
    pkg_vla = get_package_share_directory("vla_navigation")
    pkg_tb3_gz = get_package_share_directory("turtlebot3_gazebo")

    # Force Waffle model — it has a camera
    model = "waffle"

    return LaunchDescription(
        [
            SetEnvironmentVariable("TURTLEBOT3_MODEL", model),
            # ── Gazebo Sim with TurtleBot3 Waffle ──────────────────────
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(
                        pkg_tb3_gz, "launch", "turtlebot3_world.launch.py"
                    )
                ),
            ),
            # ── ros_gz_bridge: cmd_vel + camera ────────────────────────
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                arguments=[
                    "/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist",
                    "/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
                    "/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                ],
                output="screen",
            ),
            # ── DWA Planner (Waffle params) ────────────────────────────
            Node(
                package="local_planner",
                executable="dwa_planner",
                name="dwa_planner",
                output="screen",
                parameters=[
                    os.path.join(pkg_local_planner, "config", "dwa_param.yaml"),
                    os.path.join(
                        pkg_local_planner, "config", "waffle_robot_param.yaml"
                    ),
                    {"use_sim_time": True},
                ],
            ),
            # ── VLA Navigation Node ────────────────────────────────────
            Node(
                package="vla_navigation",
                executable="vla_nav_node",
                name="vla_nav_node",
                output="screen",
                parameters=[
                    os.path.join(pkg_vla, "config", "vla_nav_config.yaml"),
                    {"use_sim_time": True},
                ],
            ),
            # ── Goal Marker Spawner ────────────────────────────────────
            Node(
                package="local_planner",
                executable="goal_marker_spawner.py",
                name="goal_marker_spawner",
                output="screen",
                parameters=[
                    {"use_sim_time": True},
                    {"world_name": "turtlebot3_world"},
                ],
            ),
            # ── RViz2 ─────────────────────────────────────────────────
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                arguments=[
                    "-d",
                    os.path.join(pkg_local_planner, "rviz", "dwa_demo.rviz"),
                ],
                parameters=[{"use_sim_time": True}],
                output="screen",
            ),
        ]
    )
