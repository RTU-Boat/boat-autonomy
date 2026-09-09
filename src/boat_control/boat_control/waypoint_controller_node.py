"""ROS 2 adapter for the waypoint guidance core."""

import math
from typing import Optional

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from std_msgs.msg import Bool, String

from .guidance import (
    GuidanceCommand,
    GuidanceConfig,
    Pose2D,
    SafetyGate,
    Waypoint,
    WaypointMission,
)


def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(sin_yaw, cos_yaw)


class WaypointControllerNode(Node):
    def __init__(self) -> None:
        super().__init__("waypoint_controller")

        self.declare_parameter("control_rate_hz", 10.0)
        self.declare_parameter("acceptance_radius_m", 1.0)
        self.declare_parameter("slowdown_radius_m", 6.0)
        self.declare_parameter("max_surge_mps", 1.2)
        self.declare_parameter("min_surge_mps", 0.15)
        self.declare_parameter("max_yaw_rate_rps", 0.8)
        self.declare_parameter("heading_kp", 1.4)
        self.declare_parameter("stop_turn_error_deg", 70.0)
        self.declare_parameter("max_pose_age_s", 0.5)

        config = GuidanceConfig(
            acceptance_radius_m=self._param("acceptance_radius_m"),
            slowdown_radius_m=self._param("slowdown_radius_m"),
            max_surge_mps=self._param("max_surge_mps"),
            min_surge_mps=self._param("min_surge_mps"),
            max_yaw_rate_rps=self._param("max_yaw_rate_rps"),
            heading_kp=self._param("heading_kp"),
            stop_turn_error_rad=math.radians(self._param("stop_turn_error_deg")),
        )
        self._mission = WaypointMission(config)
        self._safety = SafetyGate(max_pose_age_s=self._param("max_pose_age_s"))
        self._pose: Optional[Pose2D] = None
        self._pose_received_s: Optional[float] = None
        self._autonomy_enabled = False
        self._last_status = ""

        self.create_subscription(Odometry, "/boat/state/odometry", self._on_odometry, 10)
        self.create_subscription(Path, "/boat/mission/waypoints", self._on_path, 10)
        self.create_subscription(Bool, "/boat/mode/autonomous", self._on_mode, 10)
        self._command_publisher = self.create_publisher(Twist, "/boat/cmd_vel_autonomy", 10)
        self._status_publisher = self.create_publisher(String, "/boat/autonomy/status", 10)

        control_rate_hz = self._param("control_rate_hz")
        if control_rate_hz <= 0.0:
            raise ValueError("control_rate_hz must be positive")
        self.create_timer(1.0 / control_rate_hz, self._tick)
        self.get_logger().info("Waypoint controller started in stopped state")

    def _param(self, name: str) -> float:
        return float(self.get_parameter(name).value)

    def _clock_s(self) -> float:
        return self.get_clock().now().nanoseconds / 1_000_000_000.0

    def _on_odometry(self, message: Odometry) -> None:
        position = message.pose.pose.position
        orientation = message.pose.pose.orientation
        values = (position.x, position.y, orientation.x, orientation.y, orientation.z, orientation.w)
        if not all(math.isfinite(value) for value in values):
            self.get_logger().error("Rejected odometry containing a non-finite value")
            return
        self._pose = Pose2D(
            x_m=position.x,
            y_m=position.y,
            yaw_rad=quaternion_to_yaw(
                orientation.x,
                orientation.y,
                orientation.z,
                orientation.w,
            ),
        )
        self._pose_received_s = self._clock_s()

    def _on_path(self, message: Path) -> None:
        try:
            self._mission.load(
                Waypoint(pose.pose.position.x, pose.pose.position.y)
                for pose in message.poses
            )
        except ValueError as error:
            self._mission.clear()
            self.get_logger().error(f"Rejected mission: {error}")
            return
        self.get_logger().info(f"Loaded {len(self._mission.waypoints)} waypoints")

    def _on_mode(self, message: Bool) -> None:
        self._autonomy_enabled = bool(message.data)
        if not self._autonomy_enabled:
            self._publish_stop("autonomy_disabled")

    def _tick(self) -> None:
        # Do not advance mission state while control is disabled or pose is absent.
        if self._pose is None:
            raw_command = GuidanceCommand.stopped("no_pose")
        elif not self._autonomy_enabled:
            raw_command = GuidanceCommand.stopped("autonomy_disabled")
        else:
            raw_command = self._mission.step(self._pose)
        command = self._safety.apply(
            raw_command,
            autonomy_enabled=self._autonomy_enabled,
            mission_loaded=self._mission.loaded,
            now_s=self._clock_s(),
            pose_received_s=self._pose_received_s,
        )

        message = Twist()
        message.linear.x = command.surge_mps
        message.angular.z = command.yaw_rate_rps
        self._command_publisher.publish(message)
        self._publish_status(command.reason)

    def _publish_stop(self, reason: str) -> None:
        self._command_publisher.publish(Twist())
        self._publish_status(reason)

    def _publish_status(self, reason: str) -> None:
        if reason == self._last_status:
            return
        message = String()
        message.data = reason
        self._status_publisher.publish(message)
        self.get_logger().info(f"Autonomy status: {reason}")
        self._last_status = reason


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WaypointControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._publish_stop("shutdown")
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
