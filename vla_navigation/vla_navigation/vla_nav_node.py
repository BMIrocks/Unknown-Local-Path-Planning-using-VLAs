"""
VLA Navigation Node — main orchestrator.

Pipeline:
  1. Camera images + odometry build a VLMaps-style semantic map (CLIP features).
  2. Natural-language commands arrive on /vla/command.
  3. The command is parsed:
       • direct coordinates  →  "go to (3, 2)"
       • relative movement   →  "go forward 2 meters"
       • semantic query      →  "go to the blue cylinder"
  4. CLIP grounding + LiDAR ranging estimate the goal's world position.
  5. A PoseStamped is published on /goal_pose.
  6. The existing DWA / VFH planner drives the robot there.

Subscriptions:  /camera/image_raw, /odom, /scan, /vla/command
Publications:   /goal_pose, /vla/status
"""

import math
import re
import numpy as np

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, LaserScan

from vla_navigation.clip_interface import CLIPInterface
from vla_navigation.semantic_map import SemanticMap


class VLANavNode(Node):
    def __init__(self):
        super().__init__("vla_nav_node")

        # ---- parameters ----
        self.declare_parameter("clip_model", "openai/clip-vit-base-patch32")
        self.declare_parameter("device", "cpu")
        self.declare_parameter("map_resolution", 0.2)
        self.declare_parameter("map_size", 100)
        self.declare_parameter("map_update_interval", 2.0)
        self.declare_parameter("similarity_threshold", 0.15)
        self.declare_parameter("camera_hfov", 1.085)
        self.declare_parameter("goal_frame", "odom")

        clip_model = self.get_parameter("clip_model").value
        device = self.get_parameter("device").value
        resolution = self.get_parameter("map_resolution").value
        map_size = self.get_parameter("map_size").value
        self.update_interval = self.get_parameter("map_update_interval").value
        self.sim_th = self.get_parameter("similarity_threshold").value
        self.camera_hfov = self.get_parameter("camera_hfov").value
        self.goal_frame = self.get_parameter("goal_frame").value

        # ---- core modules ----
        self.clip = CLIPInterface(model_name=clip_model, device=device)
        self.sem_map = SemanticMap(
            resolution=resolution, width=map_size, height=map_size
        )

        # ---- state ----
        self.latest_image = None
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0
        self.latest_scan = None
        self.have_odom = False
        self.start_x = None
        self.start_y = None

        # ---- ROS interfaces ----
        self.goal_pub = self.create_publisher(PoseStamped, "/goal_pose", 1)
        self.status_pub = self.create_publisher(String, "/vla/status", 10)

        self.create_subscription(String, "/vla/command", self._cmd_cb, 10)
        self.create_subscription(Image, "/camera/image_raw", self._img_cb, 1)
        self.create_subscription(Odometry, "/odom", self._odom_cb, 1)
        self.create_subscription(LaserScan, "/scan", self._scan_cb, 1)

        self.create_timer(self.update_interval, self._map_update_cb)

        self._publish_status("VLA Navigation ready. Send commands to /vla/command")
        self.get_logger().info("=== VLA Navigation Node started ===")

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _publish_status(self, text: str):
        msg = String()
        msg.data = text
        self.status_pub.publish(msg)

    @staticmethod
    def _yaw_from_quat(q):
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny, cosy)

    # ------------------------------------------------------------------
    # callbacks
    # ------------------------------------------------------------------
    def _img_cb(self, msg: Image):
        try:
            if msg.encoding in ("rgb8", "bgr8"):
                arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                    msg.height, msg.width, 3
                )
                if msg.encoding == "bgr8":
                    arr = arr[:, :, ::-1].copy()
                self.latest_image = arr
        except Exception as e:
            self.get_logger().warn(f"Image conversion error: {e}")

    def _odom_cb(self, msg: Odometry):
        self.robot_x = msg.pose.pose.position.x
        self.robot_y = msg.pose.pose.position.y
        self.robot_yaw = self._yaw_from_quat(msg.pose.pose.orientation)
        self.have_odom = True

        # Capture spawn/start location once so commands like "go to start" work.
        if self.start_x is None or self.start_y is None:
            self.start_x = self.robot_x
            self.start_y = self.robot_y

    def _scan_cb(self, msg: LaserScan):
        self.latest_scan = msg

    # ------------------------------------------------------------------
    # semantic map updates
    # ------------------------------------------------------------------
    def _map_update_cb(self):
        if self.latest_image is None:
            return
        try:
            from PIL import Image as PILImage

            pil = PILImage.fromarray(self.latest_image)
            feat = self.clip.encode_image(pil)

            # Project features at several distances in front of the robot
            for d in (0.5, 1.0, 1.5, 2.0, 3.0):
                fx = self.robot_x + d * math.cos(self.robot_yaw)
                fy = self.robot_y + d * math.sin(self.robot_yaw)
                self.sem_map.update(fx, fy, feat)

            pct = self.sem_map.mapped_fraction() * 100.0
            self.get_logger().info(
                f"Semantic map updated — coverage {pct:.1f}%", throttle_duration_sec=10.0
            )
        except Exception as e:
            self.get_logger().warn(f"Map update failed: {e}")

    # ------------------------------------------------------------------
    # command handling
    # ------------------------------------------------------------------
    def _cmd_cb(self, msg: String):
        cmd = msg.data.strip()
        self.get_logger().info(f"Command received: '{cmd}'")
        self._publish_status(f"Processing: {cmd}")

        goal = self._parse(cmd)
        if goal is not None:
            self._publish_goal(*goal)
        else:
            self._publish_status(f"Could not resolve: {cmd}")
            self.get_logger().warn(f"Unresolved command: {cmd}")

    def _parse(self, cmd: str):
        low = cmd.lower().strip()

        # 0) return-to-start aliases
        if re.search(r"\b(start|home|origin|spawn)\b", low) and re.search(
            r"\b(go|move|navigate|return|back)\b", low
        ):
            if self.start_x is not None and self.start_y is not None:
                self._publish_status(
                    f"Goal: start/home ({self.start_x:.2f}, {self.start_y:.2f})"
                )
                return (self.start_x, self.start_y)
            self._publish_status("Start position not available yet, using (0.0, 0.0)")
            return (0.0, 0.0)

        # 1) direct coordinates: go to (3.0, 2.0)  /  navigate to 3 2
        m = re.search(
            r"(?:go|navigate|move|head)\s+(?:to\s+)?\(?\s*(-?[\d.]+)\s*[,\s]\s*(-?[\d.]+)\s*\)?",
            low,
        )
        if m:
            x, y = float(m.group(1)), float(m.group(2))
            self._publish_status(f"Goal: coords ({x:.2f}, {y:.2f})")
            return (x, y)

        # 2) relative forward: go forward 2 meters / move 2 m forward / forward 2
        m = re.search(
            r"(?:go|move)?\s*forward\s+(-?[\d.]+)\s*(?:m|meter|meters)?",
            low,
        )
        if not m:
            m = re.search(
                r"(?:go|move)\s+(-?[\d.]+)\s*(?:m|meter|meters)\s+forward",
                low,
            )
        if m:
            d = float(m.group(1))
            x = self.robot_x + d * math.cos(self.robot_yaw)
            y = self.robot_y + d * math.sin(self.robot_yaw)
            self._publish_status(f"Goal: {d}m forward → ({x:.2f}, {y:.2f})")
            return (x, y)

        # 2b) relative backward: go backward 1 meter
        m = re.search(
            r"(?:go|move)?\s*back(?:ward)?\s+(-?[\d.]+)\s*(?:m|meter|meters)?",
            low,
        )
        if m:
            d = float(m.group(1))
            x = self.robot_x - d * math.cos(self.robot_yaw)
            y = self.robot_y - d * math.sin(self.robot_yaw)
            self._publish_status(f"Goal: {d}m backward → ({x:.2f}, {y:.2f})")
            return (x, y)

        # 3) semantic: go to the blue cylinder / find red box / head to white pole
        m = re.search(
            r"(?:go|navigate|move|find|reach|head|return|back)\s+(?:to\s+)?(?:the\s+)?(.+)",
            low,
        )
        if m:
            query = self._normalize_query(m.group(1).strip())
            return self._semantic_goal(query)

        # 4) bare semantic query: "white cylinder" / "red wall"
        if re.fullmatch(r"[a-z][a-z0-9\s\-]{1,60}", low):
            query = self._normalize_query(low)
            if query:
                return self._semantic_goal(query)

        return None

    @staticmethod
    def _normalize_query(query: str) -> str:
        """Remove common filler words so semantic grounding is less brittle."""
        q = query.lower().strip()
        q = re.sub(r"\b(please|kindly|the|a|an|to|towards)\b", " ", q)
        q = re.sub(r"\s+", " ", q).strip()
        return q

    # ------------------------------------------------------------------
    # semantic goal resolution (CLIP + VLMaps + LiDAR)
    # ------------------------------------------------------------------
    def _semantic_goal(self, query: str):
        self.get_logger().info(f"Semantic query: '{query}'")

        # --- try semantic map first ---
        try:
            tf = self.clip.encode_text(query)
            result = self.sem_map.query(tf, threshold=self.sim_th)
            if result is not None:
                x, y, sc = result
                self.get_logger().info(
                    f"Map hit: '{query}' → ({x:.2f},{y:.2f}) score={sc:.3f}"
                )
                self._publish_status(
                    f"Found '{query}' in map ({x:.2f},{y:.2f}) [score={sc:.2f}]"
                )
                return (x, y)
        except ModuleNotFoundError as e:
            self._publish_status(
                "Semantic model dependency missing. Install in .venv_vla: "
                "python -m pip install torch transformers Pillow"
            )
            self.get_logger().warn(f"Missing dependency: {e}")
            return None
        except Exception as e:
            self.get_logger().warn(f"Map query error: {e}")

        # --- fall back to visual grounding on live image ---
        if self.latest_image is not None and self.latest_scan is not None:
            try:
                return self._visual_ground(query)
            except Exception as e:
                self.get_logger().warn(f"Visual grounding error: {e}")

        self._publish_status(f"Cannot find '{query}' — try exploring first")
        return None

    def _visual_ground(self, query: str):
        """Use CLIP patch grounding + LiDAR to locate an object."""
        from PIL import Image as PILImage

        pil = PILImage.fromarray(self.latest_image)
        row, col, score = self.clip.ground_object_in_image(pil, query, grid_size=5)

        if score < self.sim_th:
            return None

        # patch column → bearing angle relative to robot
        centre_col = (col + 0.5) / 5.0  # normalised 0-1
        bearing_cam = (centre_col - 0.5) * self.camera_hfov
        bearing_world = self.robot_yaw + bearing_cam

        # LiDAR distance at that bearing
        scan = self.latest_scan
        angle = bearing_cam
        idx = int((angle - scan.angle_min) / scan.angle_increment)
        idx = max(0, min(idx, len(scan.ranges) - 1))

        window = 5
        dists = [
            scan.ranges[i]
            for i in range(max(0, idx - window), min(len(scan.ranges), idx + window))
            if scan.range_min < scan.ranges[i] < scan.range_max
        ]
        dist = float(np.median(dists)) if dists else 2.0

        goal_dist = max(0.3, dist - 0.4)  # stop before the object
        x = self.robot_x + goal_dist * math.cos(bearing_world)
        y = self.robot_y + goal_dist * math.sin(bearing_world)

        self.get_logger().info(
            f"Visual grounding: '{query}' bearing={math.degrees(bearing_cam):.1f}° "
            f"dist={dist:.2f}m → goal ({x:.2f},{y:.2f}) score={score:.3f}"
        )
        self._publish_status(
            f"Spotted '{query}' at {dist:.1f}m → goal ({x:.2f},{y:.2f})"
        )
        return (x, y)

    # ------------------------------------------------------------------
    # publish goal
    # ------------------------------------------------------------------
    def _publish_goal(self, x: float, y: float):
        goal = PoseStamped()
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.header.frame_id = self.goal_frame
        goal.pose.position.x = float(x)
        goal.pose.position.y = float(y)
        goal.pose.position.z = 0.0

        yaw = math.atan2(y - self.robot_y, x - self.robot_x)
        goal.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.orientation.w = math.cos(yaw / 2.0)

        self.goal_pub.publish(goal)
        self.get_logger().info(f"Published goal: ({x:.2f}, {y:.2f})")


def main(args=None):
    rclpy.init(args=args)
    node = VLANavNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
