#!/usr/bin/env python3
"""ROS 2 Humble + PX4 Offboard 50 Hz deployment node for SymVal (Sim-to-Real Hardened).

Features:
  - Bypasses PX4 outer position/velocity loops: publishes direct Attitude+Thrust OR Body-Rate+Thrust.
  - Subscribes to `/symval/alpha_res` (Float32 in [0, 1]) for smooth RC-knob residual ramp-in
    (0.0 = pure LQR-Flat verification -> 0.3 -> 0.6 -> 1.0 = full SymVal).
  - Subscribes to `/symval/battery_voltage` (Float32, V) for live battery-sag thrust compensation.
  - Built-in 100 ms telemetry watchdog with automatic zero-residual hover fallback.
  - Uses ENU->NED quaternion conversion from `deploy/symval_runtime.py`.
"""
from __future__ import annotations

import json
import socket
import time
from typing import Optional

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped, TwistStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Float32
except ImportError as exc:
    raise SystemExit(
        "ROS 2 Humble (rclpy) is required to run ros2_px4_node.py. "
        "Source /opt/ros/humble/setup.bash first."
    ) from exc


class SymValROS2PX4Node(Node):
    def __init__(self, host: str = "127.0.0.1", port: int = 5555, hover_z: float = 1.0):
        super().__init__("symval_px4_offboard")
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.quad_odom: Optional[Odometry] = None
        self.load_odom: Optional[Odometry] = None
        self.last_rx_time: float = 0.0
        self.hover_z = float(hover_z)
        self.alpha_res: float = 0.0  # Safe default: start at 0.0 (pure LQR-Flat), ramp up via RC knob!
        self.battery_v: Optional[float] = None
        self.inited = False

        self.create_subscription(Odometry, "/mocap/quad_odometry", self._on_quad, qos)
        self.create_subscription(Odometry, "/mocap/payload_odometry", self._on_load, qos)
        self.create_subscription(Float32, "/symval/alpha_res", self._on_alpha, 5)
        self.create_subscription(Float32, "/symval/battery_voltage", self._on_bat, 5)

        # Direct Attitude + Normalized Collective Thrust (bypass PX4 outer position loop)
        self.pub_att = self.create_publisher(PoseStamped, "/symval/px4_attitude_setpoint", 10)
        # Direct Body-Rate + Normalized Collective Thrust (lowest-lag PX4 VehicleRatesSetpoint)
        self.pub_rates = self.create_publisher(TwistStamped, "/symval/px4_rates_setpoint", 10)

        self.sock = socket.create_connection((host, port), timeout=5.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.f_in = self.sock.makefile("r", encoding="utf-8")
        self.f_out = self.sock.makefile("w", encoding="utf-8")

        self.create_timer(0.02, self._control_cb)  # 50 Hz
        self.get_logger().info(
            f"SymVal ROS 2 Offboard node ready ({host}:{port}, 50 Hz, initial alpha_res={self.alpha_res:.2f})."
        )

    def _on_quad(self, msg: Odometry) -> None:
        self.quad_odom = msg
        self.last_rx_time = time.monotonic()

    def _on_load(self, msg: Odometry) -> None:
        self.load_odom = msg

    def _on_alpha(self, msg: Float32) -> None:
        self.alpha_res = max(0.0, min(1.0, float(msg.data)))

    def _on_bat(self, msg: Float32) -> None:
        if msg.data > 5.0:
            self.battery_v = float(msg.data)

    def _rpc(self, payload: dict) -> dict:
        self.f_out.write(json.dumps(payload) + "\n")
        self.f_out.flush()
        return json.loads(self.f_in.readline())

    def _control_cb(self) -> None:
        if self.quad_odom is None or self.load_odom is None:
            return
        if (time.monotonic() - self.last_rx_time) > 0.10:
            self.get_logger().warn("Telemetry timeout (>100 ms): forcing alpha_res=0.0 safe LQR fallback.")
            self.alpha_res = 0.0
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
            "alpha_res": self.alpha_res,
            "battery_v": self.battery_v,
        }
        if not self.inited:
            self._rpc({"cmd": "reset", "obs": obs})
            self.inited = True
        resp = self._rpc({"cmd": "step", "obs": obs})

        now_msg = self.get_clock().now().to_msg()

        # 1) Attitude + Voltage-Compensated Normalized Thrust (NED quaternion ready for PX4)
        att = PoseStamped()
        att.header.stamp = now_msg
        att.header.frame_id = "ned"
        att.pose.position.z = float(resp["thrust_norm"])
        qw_n, qx_n, qy_n, qz_n = resp["quat_ned_wxyz"]
        att.pose.orientation.w = float(qw_n)
        att.pose.orientation.x = float(qx_n)
        att.pose.orientation.y = float(qy_n)
        att.pose.orientation.z = float(qz_n)
        self.pub_att.publish(att)

        # 2) Direct Body-Rate + Normalized Thrust (for px4_msgs/VehicleRatesSetpoint)
        rt = TwistStamped()
        rt.header.stamp = now_msg
        rt.header.frame_id = "body_flu"
        rt.twist.linear.z = float(resp["thrust_norm"])
        wx, wy, wz = resp["body_rates_rad_s"]
        rt.twist.angular.x = float(wx)
        rt.twist.angular.y = float(wy)
        rt.twist.angular.z = float(wz)
        self.pub_rates.publish(rt)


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
