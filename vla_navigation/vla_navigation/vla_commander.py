#!/usr/bin/env python3
"""VLA Commander — send natural-language navigation commands interactively."""

import sys
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class VLACommander(Node):
    def __init__(self):
        super().__init__("vla_commander")
        self.cmd_pub = self.create_publisher(String, "/vla/command", 10)
        self.create_subscription(String, "/vla/status", self._status_cb, 10)
        self.get_logger().info("VLA Commander ready")
        self.get_logger().info("  go to (3.0, 2.0)         — coordinate goal")
        self.get_logger().info("  go to the blue cylinder   — semantic goal")
        self.get_logger().info("  go forward 2 meters       — relative goal")

    def _status_cb(self, msg: String):
        print(f"  [VLA] {msg.data}")

    def send(self, text: str):
        m = String()
        m.data = text
        self.cmd_pub.publish(m)
        self.get_logger().info(f"Sent: {text}")


def main(args=None):
    rclpy.init(args=args)
    node = VLACommander()

    # Single-shot mode: pass command as CLI arguments
    if len(sys.argv) > 1:
        import time

        time.sleep(0.5)  # let publisher discover subscribers
        node.send(" ".join(sys.argv[1:]))
        rclpy.spin_once(node, timeout_sec=3.0)
        node.destroy_node()
        rclpy.shutdown()
        return

    # Interactive REPL
    spin_t = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_t.start()

    try:
        while True:
            cmd = input("\nVLA> ").strip()
            if cmd.lower() in ("quit", "exit", "q"):
                break
            if cmd:
                node.send(cmd)
    except (EOFError, KeyboardInterrupt):
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
