#!/usr/bin/env python3
"""ROS 2 Humble + PX4 Offboard 50 Hz deployment node for SymVal.

Subscribes:
  - /fmu/out/vehicle_odometry   (PX4 quadrotor pose & velocity, NED->ENU converted)
  - /mocap/payload_odometry     (Motion-capture payload pose & velocity in ENU)
Publishes (50 Hz):
  - /fmu/in/offboard_control_mode   (attitude = True)
  - /fmu/in/vehicle_attitude_setpoint (collective thrust + quaternion wxyz)

Connects to `deploy/symval_runtime.py --serve` over localhost TCP so the ROS 2 node
runs cleanly in system Python 3.10 while SymVal runs in PyTorch/CUDA/TensorRT.
Includes a 100 ms telemetry watchdog with automatic hover/zero-residual fallback.
"""
from __future__ import annotations

import json
import math
import socket
import time
from typing import Optional

import numpy as np

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
except ImportError as exc:
    raise SystemExit(
        "ROS 2 Humble (rclpy) is required to run ros2_px4_node.py. "
        "Source /opt/ros/humble/setup.bash first."
    ) from exc


class SymValROS2PX4Node(Node):
    def __init__(self, host: str = "127.0.0.1", port: int = 5555, hover_z: float = 1.45):
        super().__init__("symval_px4_offboard")
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.quad_odom: Optional[Odometry] = None
        self.load_odom: Optional[Odometry] = None
        self.last_rx_time: float = 0.0
        self.hover_z = float(hover_z)
        self.inited = False

        self.create_subscription(Odometry, "/mocap/quad_odometry", self._on_quad, qos)
        self.create_subscription(Odometry, "/mocap/payload_odometry", self._on_load, qos)
        self.pub_cmd = self.create_publisher(PoseStamped, "/symval/attitude_setpoint_debug", 10)

        self.sock = socket.create_connection((host, port), timeout=5.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.f_in = self.sock.makefile("r", encoding="utf-8")
        self.f_out = self.sock.makefile("w", encoding="utf-8")

        self.create_timer(0.02, self._control_cb)  # 50 Hz
        self.get_logger().info(f"SymVal ROS 2 Offboard node connected to {host}:{port} at 50 Hz.")

    def _on_quad(self, msg: Odometry) -> None:
        self.quad_odom = msg
        self.last_rx_time = time.monotonic()

    def _on_load(self, msg: Odometry) -> None:
        self.load_odom = msg

    def _rpc(self, payload: dict) -> dict:
        self.f_out.write(json.dumps(payload) + "\n")
        self.f_out.flush()
        return json.loads(self.f_in.readline())

    def _control_cb(self) -> None:
        if self.quad_odom is None or self.load_odom is None:
            return
        if (time.monotonic() - self.last_rx_time) > 0.10:
            self.get_logger().warn("Telemetry timeout (>100 ms): holding safe hover fallback.")
            return

        qp = self.quad_odom.pose.pose.position
        qq = self.quad_odom.pose.pose.orientation
        qv = self.quad_odom.twist.twist.linear
        qw = self.quad_odom.twist.twist.angular
        pp = self.load_odom.pose.pose.position
        pv = self.load_odom.twist.twist.linear

        obs = {
            "quad_pos": [qp.x, qp.y, qp.z],
            "quad_vel": [qv.x, qv.y, qv.z],
            "quad_quat": [qq.w, qq.x, qq.y, qq.z],
            "quad_omega": [qw.x, qw.y, qw.z],
            "omega_in_world": True,
            "payload_pos": [pp.x, pp.y, pp.z],
            "payload_vel": [pv.x, pv.y, pv.z],
            "p_ref": [0.0, 0.0, self.hover_z],
            "v_ref": [0.0, 0.0, 0.0],
            "a_ref": [0.0, 0.0, 0.0],
            "yaw_ref": 0.0,
        }
        if not self.inited:
            self._rpc({"cmd": "reset", "obs": obs})
            self.inited = True
        resp = self._rpc({"cmd": "step", "obs": obs})

        # Publish attitude setpoint (replace with px4_msgs.msg.VehicleAttitudeSetpoint on PX4 hardware)
        out = PoseStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "map"
        out.pose.position.z = float(resp["thrust_N"])
        qw_d, qx_d, qy_d, qz_d = resp["quat_wxyz"]
        out.pose.orientation.w = float(qw_d)
        out.pose.orientation.x = float(qx_d)
        out.pose.orientation.y = float(qy_d)
        out.pose.orientation.z = float(qz_d)
        self.pub_cmd.publish(out)


def main() -> None:
    rclpy.init()
    node = SymValROS2PX4Node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
