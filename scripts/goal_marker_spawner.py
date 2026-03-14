#!/usr/bin/env python3
"""
Goal Marker Spawner - spawns a visual marker in Gazebo Sim wherever
the user clicks '2D Goal Pose' in RViz.

Uses 'gz service' CLI to interact with Gazebo Sim (new Gazebo).
Delete + respawn approach for updating marker position.
"""

import os
import subprocess
import tempfile
import threading

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped


GOAL_MARKER_SDF = """\
<?xml version="1.0" ?>
<sdf version="1.9">
  <model name="goal_marker">
    <static>true</static>
    <link name="pole">
      <visual name="pole_vis">
        <geometry>
          <cylinder>
            <radius>0.02</radius>
            <length>1.0</length>
          </cylinder>
        </geometry>
        <material>
          <ambient>0.2 0.8 0.2 1</ambient>
          <diffuse>0.2 0.9 0.2 1</diffuse>
        </material>
      </visual>
    </link>
    <link name="flag">
      <pose>0 0 0.55 0 0 0</pose>
      <visual name="flag_vis">
        <geometry>
          <sphere>
            <radius>0.08</radius>
          </sphere>
        </geometry>
        <material>
          <ambient>1.0 0.8 0.0 1</ambient>
          <diffuse>1.0 0.9 0.0 1</diffuse>
          <emissive>0.3 0.25 0.0 1</emissive>
        </material>
      </visual>
    </link>
    <link name="base">
      <pose>0 0 -0.48 0 0 0</pose>
      <visual name="base_vis">
        <geometry>
          <cylinder>
            <radius>0.12</radius>
            <length>0.02</length>
          </cylinder>
        </geometry>
        <material>
          <ambient>0.0 1.0 0.0 1</ambient>
          <diffuse>0.0 1.0 0.0 1</diffuse>
          <emissive>0.0 0.4 0.0 1</emissive>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""

MODEL_NAME = "goal_marker"


class GoalMarkerSpawner(Node):
    def __init__(self):
        super().__init__("goal_marker_spawner")
        self.spawned = False
        self._busy = False

        self.declare_parameter("world_name", "turtlebot3_world")
        self.world_name = self.get_parameter("world_name").as_string()

        self.goal_sub = self.create_subscription(
            PoseStamped, "/goal_pose", self.goal_callback, 1
        )

        self.get_logger().info(
            f"Goal Marker Spawner ready (Gazebo Sim world: {self.world_name})"
        )

    def goal_callback(self, msg):
        if self._busy:
            self.get_logger().info("Marker update in progress, skipping")
            return

        self._busy = True
        x = msg.pose.position.x
        y = msg.pose.position.y
        self.get_logger().info(f"Goal received -> marker at ({x:.2f}, {y:.2f})")

        self._pending_pose = msg.pose

        # Run spawn/delete in a thread to avoid blocking the executor
        thread = threading.Thread(target=self._update_marker, daemon=True)
        thread.start()

    def _update_marker(self):
        try:
            if self.spawned:
                self._delete_marker()
            self._spawn_marker()
        except Exception as e:
            self.get_logger().error(f"Marker update failed: {e}")
        finally:
            self._busy = False

    def _delete_marker(self):
        try:
            result = subprocess.run(
                [
                    "gz", "service", "-s",
                    f"/world/{self.world_name}/remove",
                    "--reqtype", "gz.msgs.Entity",
                    "--reptype", "gz.msgs.Boolean",
                    "--timeout", "5000",
                    "--req", f'name: "{MODEL_NAME}" type: 2',
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                self.get_logger().info("Old marker deleted")
            else:
                self.get_logger().warn(f"Delete failed: {result.stderr.strip()}")
        except subprocess.TimeoutExpired:
            self.get_logger().warn("Delete command timed out")

        self.spawned = False

    def _spawn_marker(self):
        pose = self._pending_pose
        x = pose.position.x
        y = pose.position.y

        # Write SDF to a temp file so gz service can read it
        fd, sdf_path = tempfile.mkstemp(suffix=".sdf")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(GOAL_MARKER_SDF)

            req = (
                f'sdf_filename: "{sdf_path}", '
                f'name: "{MODEL_NAME}", '
                f"pose: {{position: {{x: {x}, y: {y}, z: 0.5}}}}"
            )

            result = subprocess.run(
                [
                    "gz", "service", "-s",
                    f"/world/{self.world_name}/create",
                    "--reqtype", "gz.msgs.EntityFactory",
                    "--reptype", "gz.msgs.Boolean",
                    "--timeout", "5000",
                    "--req", req,
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )

            if result.returncode == 0:
                self.spawned = True
                self.get_logger().info("Goal marker placed in Gazebo!")
            else:
                self.get_logger().warn(f"Spawn failed: {result.stderr.strip()}")
        except subprocess.TimeoutExpired:
            self.get_logger().warn("Spawn command timed out")
        finally:
            try:
                os.unlink(sdf_path)
            except OSError:
                pass


def main(args=None):
    rclpy.init(args=args)
    node = GoalMarkerSpawner()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
