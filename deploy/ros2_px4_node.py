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
import math
import socket
import time
from typing import Optional, Tuple


def check_flight_envelope_guard(
    quad_pos: Tuple[float, float, float],
    quad_quat_wxyz: Tuple[float, float, float, float],
    payload_pos: Tuple[float, float, float],
    geofence_xyz: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    max_tilt_cos: float,
    max_swing_cos: float,
) -> Optional[str]:
    """Return violation reason string if geofence, body tilt, or cable swing exceeds safety bounds."""
    (xmin, xmax), (ymin, ymax), (zmin, zmax) = geofence_xyz
    qx, qy, qz = quad_pos
    if not (xmin <= qx <= xmax and ymin <= qy <= ymax and zmin <= qz <= zmax):
        return f"geofence_violation pos=({qx:.2f},{qy:.2f},{qz:.2f})"
    w, x, y, z = quad_quat_wxyz
    # Body +z axis z-component in world frame: R_33 = 1 - 2*(x^2 + y^2)
    cos_tilt = 1.0 - 2.0 * (x * x + y * y)
    if cos_tilt < max_tilt_cos:
        return f"tilt_guard cos_tilt={cos_tilt:.3f}"
    dx, dy, dz = payload_pos[0] - qx, payload_pos[1] - qy, payload_pos[2] - qz
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dist > 0.15:
        cos_swing = -dz / dist  # 1.0 when hanging straight down
        if cos_swing < max_swing_cos:
            return f"swing_guard cos_swing={cos_swing:.3f}"
    return None

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped, TwistStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Bool, Float32, String
    _HAS_RCLPY = True
except ImportError:
    _HAS_RCLPY = False
    Node = object  # type: ignore[assignment,misc]


class SymValROS2PX4Node(Node):
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5555,
        hover_z: float = 1.0,
        min_engage_z: float = 0.6,
        geofence_xyz: tuple = ((-2.8, 2.8), (-2.8, 2.8), (0.35, 3.2)),
        max_tilt_deg: float = 55.0,
        max_swing_deg: float = 55.0,
    ):
        super().__init__("symval_px4_offboard")
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.quad_odom: Optional[Odometry] = None
        self.load_odom: Optional[Odometry] = None
        self.last_quad_rx_time: float = 0.0
        self.last_load_rx_time: float = 0.0
        self.hover_z = float(hover_z)
        self.min_engage_z = float(min_engage_z)
        self.geofence_xyz = geofence_xyz
        self.max_tilt_cos = float(math.cos(math.radians(max_tilt_deg)))
        self.max_swing_cos = float(math.cos(math.radians(max_swing_deg)))
        self.engaged: bool = False          # Takeoff stays in Pixhawk native Position mode!
        self.alpha_res: float = 0.0         # Smooth RC-knob residual ramp-in [0.0 -> 1.0]
        self.battery_v: Optional[float] = None
        self.warmed: bool = False
        self.task_name: str = "hover"
        self.task_refs: Optional[dict] = None
        self.task_step: int = 0
        self.state = "STANDBY_PX4_POSCTL"

        self.create_subscription(Odometry, "/mocap/quad_odometry", self._on_quad, qos)
        self.create_subscription(Odometry, "/mocap/payload_odometry", self._on_load, qos)
        self.create_subscription(Bool, "/symval/engage", self._on_engage, 5)
        self.create_subscription(Float32, "/symval/alpha_res", self._on_alpha, 5)
        self.create_subscription(Float32, "/symval/battery_voltage", self._on_bat, 5)
        self.create_subscription(String, "/symval/task_name", self._on_task, 5)

        self.pub_att = self.create_publisher(PoseStamped, "/symval/px4_attitude_setpoint", 10)
        self.pub_rates = self.create_publisher(TwistStamped, "/symval/px4_rates_setpoint", 10)
        self.pub_rates_frd = self.create_publisher(TwistStamped, "/symval/px4_rates_frd_setpoint", 10)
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
        self.last_quad_rx_time = time.monotonic()

    def _on_load(self, msg: Odometry) -> None:
        self.load_odom = msg
        self.last_load_rx_time = time.monotonic()

    def _on_engage(self, msg: Bool) -> None:
        self.engaged = bool(msg.data)
        if not self.engaged:
            self.state = "STANDBY_PX4_POSCTL"
            self.task_step = 0

    def _on_task(self, msg: String) -> None:
        name = msg.data.strip() or "hover"
        self.task_name = name
        self.task_step = 0
        if name == "hover":
            self.task_refs = None
        else:
            self.task_refs = self._rpc({"cmd": "get_task_refs", "task": name})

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
        now_t = time.monotonic()
        if (now_t - self.last_quad_rx_time) > 0.10 or (now_t - self.last_load_rx_time) > 0.10:
            if self.state != "FALLBACK_PX4_POSCTL":
                self.get_logger().warn(
                    "Mocap timeout (>100 ms on quad or payload): releasing Offboard back to Pixhawk Position/Hold."
                )
            self.state = "FALLBACK_PX4_POSCTL"
            self.engaged = False
            self.warmed = False
            self.task_step = 0
            self._publish_state()
            return

        qp = self.quad_odom.pose.pose.position
        qq = self.quad_odom.pose.pose.orientation
        qv = self.quad_odom.twist.twist.linear
        qw = self.quad_odom.twist.twist.angular
        pp = self.load_odom.pose.pose.position
        pv = self.load_odom.twist.twist.linear

        # Reference state & future preview (hover or loaded maneuver)
        ref_preview = None
        if self.task_refs is not None and self.engaged:
            idx = min(self.task_step, int(self.task_refs["episode_steps"]))
            p_ref = self.task_refs["p_ref"][idx]
            v_ref = self.task_refs["v_ref"][idx]
            a_ref = self.task_refs["a_ref"][idx]
            ref_preview = self.task_refs["ref_previews"][idx]
        else:
            p_ref = [0.0, 0.0, self.hover_z]
            v_ref = [0.0, 0.0, 0.0]
            a_ref = [0.0, 0.0, 0.0]

        obs = {
            "quad_pos": [qp.x, qp.y, qp.z],
            "quad_vel": [qv.x, qv.y, qv.z],
            "quad_quat": [qq.w, qq.x, qq.y, qq.z],
            "quad_omega": [qw.x, qw.y, qw.z],
            "omega_in_world": False,  # PX4 / MAVROS odometry angular velocity is already in body frame
            "payload_pos": [pp.x, pp.y, pp.z],
            "payload_vel": [pv.x, pv.y, pv.z],
            "p_ref": p_ref,
            "v_ref": v_ref,
            "a_ref": a_ref,
            "yaw_ref": 0.0,
            "alpha_res": self.alpha_res,
            "battery_v": self.battery_v,
        }

        # Keep Pixhawk native Position controller active during takeoff / low altitude / disengage,
        # while continuously pre-warming the 32-step SymVal history buffer.
        if not self.engaged or qp.z < self.min_engage_z:
            self.state = "STANDBY_PX4_POSCTL"
            if not self.warmed:
                self._rpc({"cmd": "reset", "obs": obs})
                self.warmed = True
            else:
                self._rpc({"cmd": "observe", "obs": obs})
            self._publish_state()
            return

        # Hard indoor geofence + tilt + cable-swing safety guard -> fallback to Pixhawk Position
        violation = check_flight_envelope_guard(
            (qp.x, qp.y, qp.z),
            (qq.w, qq.x, qq.y, qq.z),
            (pp.x, pp.y, pp.z),
            self.geofence_xyz,
            self.max_tilt_cos,
            self.max_swing_cos,
        )
        if violation is not None:
            self.get_logger().warn(f"Safety guard triggered ({violation}): falling back to Pixhawk Position/Hold.")
            self.state = "FALLBACK_PX4_POSCTL"
            self.engaged = False
            self.warmed = False
            self.task_step = 0
            self._publish_state()
            return

        if not self.warmed:
            self._rpc({"cmd": "reset", "obs": obs})
            self.warmed = True
        self.state = "OFFBOARD_ACTIVE"
        step_req = {"cmd": "step", "obs": obs}
        if ref_preview is not None:
            step_req["ref_preview"] = ref_preview
        resp = self._rpc(step_req)
        if self.task_refs is not None:
            self.task_step += 1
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

        # 2a) Body-Rate + Projected Normalized Thrust in ROS FLU frame (for MAVROS setpoint_raw/attitude)
        rt = TwistStamped()
        rt.header.stamp = now_msg
        rt.header.frame_id = "body_flu"
        rt.twist.linear.z = float(resp["thrust_norm_proj"])
        wx, wy, wz = resp["body_rates_flu_rad_s"]
        rt.twist.angular.x = float(wx)
        rt.twist.angular.y = float(wy)
        rt.twist.angular.z = float(wz)
        self.pub_rates.publish(rt)

        # 2b) Body-Rate + Projected Normalized Thrust in PX4 FRD frame (for px4_msgs/VehicleRatesSetpoint)
        rt_frd = TwistStamped()
        rt_frd.header.stamp = now_msg
        rt_frd.header.frame_id = "body_frd"
        rt_frd.twist.linear.z = -float(resp["thrust_norm_proj"])
        wx_f, wy_f, wz_f = resp["body_rates_frd_rad_s"]
        rt_frd.twist.angular.x = float(wx_f)
        rt_frd.twist.angular.y = float(wy_f)
        rt_frd.twist.angular.z = float(wz_f)
        self.pub_rates_frd.publish(rt_frd)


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
