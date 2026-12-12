#!/usr/bin/env python3
"""ROS 2 Humble + PX4 Offboard 50 Hz deployment node for SymVal (Flight-Test Safe State Machine).

Flight-test safety state machine:
  1. STANDBY_PX4_POSCTL (Default):
     - Takeoff, payload liftoff, and initial hover are handled strictly by Pixhawk's native
       PX4 Position/Hold controller (never a custom slung-load outer loop on the ground).
     - This node continuously monitors mocap telemetry and pre-warms the SymVal history buffer.
  2. OFFBOARD_ACTIVE (Only when airborne z > 0.6 m AND `/symval/engage == True` AND mocap fresh):
     - Hands over to 50 Hz SymVal direct Attitude+Thrust / Body-Rate+Thrust Offboard control.
     - Starts at `alpha_res = 0.0` (LQR-Flat chassis) and ramps smoothly to `1.0` via `/symval/alpha_res`.
  3. FALLBACK_PX4_POSCTL (On mocap timeout > 100 ms OR `/symval/engage == False`):
     - Immediately ceases attitude/rate publishing and requests handover back to Pixhawk's
       native Position/Hold controller.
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
    from std_msgs.msg import Bool, Float32, String
except ImportError as exc:
    raise SystemExit(
        "ROS 2 Humble (rclpy) is required to run ros2_px4_node.py. "
        "Source /opt/ros/humble/setup.bash first."
    ) from exc


class SymValROS2PX4Node(Node):
    def __init__(self, host: str = "127.0.0.1", port: int = 5555, hover_z: float = 1.0, min_engage_z: float = 0.6):
        super().__init__("symval_px4_offboard")
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.quad_odom: Optional[Odometry] = None
        self.load_odom: Optional[Odometry] = None
        self.last_rx_time: float = 0.0
        self.hover_z = float(hover_z)
        self.min_engage_z = float(min_engage_z)
        self.engaged: bool = False          # Takeoff stays in Pixhawk native Position mode!
        self.alpha_res: float = 0.0         # Smooth RC-knob residual ramp-in [0.0 -> 1.0]
        self.battery_v: Optional[float] = None
        self.inited = False
        self.state = "STANDBY_PX4_POSCTL"

        self.create_subscription(Odometry, "/mocap/quad_odometry", self._on_quad, qos)
        self.create_subscription(Odometry, "/mocap/payload_odometry", self._on_load, qos)
        self.create_subscription(Bool, "/symval/engage", self._on_engage, 5)
        self.create_subscription(Float32, "/symval/alpha_res", self._on_alpha, 5)
        self.create_subscription(Float32, "/symval/battery_voltage", self._on_bat, 5)

        self.pub_att = self.create_publisher(PoseStamped, "/symval/px4_attitude_setpoint", 10)
        self.pub_rates = self.create_publisher(TwistStamped, "/symval/px4_rates_setpoint", 10)
        self.pub_mode = self.create_publisher(String, "/symval/flight_state", 5)

        self.sock = socket.create_connection((host, port), timeout=5.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.f_in = self.sock.makefile("r", encoding="utf-8")
        self.f_out = self.sock.makefile("w", encoding="utf-8")

        self.create_timer(0.02, self._control_cb)  # 50 Hz
        self.get_logger().info(
            f"SymVal ROS 2 node ready ({host}:{port}, 50 Hz). "
            "Takeoff & hover use Pixhawk native Position controller; publish /symval/engage=True airborne to activate."
        )

    def _on_quad(self, msg: Odometry) -> None:
        self.quad_odom = msg
        self.last_rx_time = time.monotonic()

    def _on_load(self, msg: Odometry) -> None:
        self.load_odom = msg

    def _on_engage(self, msg: Bool) -> None:
        self.engaged = bool(msg.data)
        if not self.engaged:
            self.state = "STANDBY_PX4_POSCTL"

    def _on_alpha(self, msg: Float32) -> None:
        self.alpha_res = max(0.0, min(1.0, float(msg.data)))

    def _on_bat(self, msg: Float32) -> None:
        if msg.data > 5.0:
            self.battery_v = float(msg.data)

    def _rpc(self, payload: dict) -> dict:
        self.f_out.write(json.dumps(payload) + "\n")
        self.f_out.flush()
        return json.loads(self.f_in.readline())

    def _publish_state(self) -> None:
        msg = String()
        msg.data = self.state
        self.pub_mode.publish(msg)

    def _control_cb(self) -> None:
        if self.quad_odom is None or self.load_odom is None:
            return
        if (time.monotonic() - self.last_rx_time) > 0.10:
            if self.state != "FALLBACK_PX4_POSCTL":
                self.get_logger().warn(
                    "Mocap timeout (>100 ms): releasing Offboard back to Pixhawk native Position/Hold controller."
                )
            self.state = "FALLBACK_PX4_POSCTL"
            self.engaged = False
            self.inited = False
            self._publish_state()
            return

        qp = self.quad_odom.pose.pose.position
        qq = self.quad_odom.pose.pose.orientation
        qv = self.quad_odom.twist.twist.linear
        qw = self.quad_odom.twist.twist.angular
        pp = self.load_odom.pose.pose.position
        pv = self.load_odom.twist.twist.linear

        # Keep Pixhawk native Position controller active during takeoff / low altitude / disengage
        if not self.engaged or qp.z < self.min_engage_z:
            self.state = "STANDBY_PX4_POSCTL"
            self.inited = False
            self._publish_state()
            return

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
            self.state = "OFFBOARD_ACTIVE"
        resp = self._rpc({"cmd": "step", "obs": obs})
        self._publish_state()

        now_msg = self.get_clock().now().to_msg()

        # 1) Attitude + Voltage-Compensated Normalized Thrust (NED quaternion for PX4)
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
