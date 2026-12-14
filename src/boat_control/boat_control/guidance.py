"""ROS-independent waypoint guidance and command safety gating.

The core stays independent from ROS so it can be replayed against logs and tested
without a vehicle or simulator. Commands use SI units: metres per second and
radians per second.
"""

from dataclasses import dataclass
import math
from typing import Iterable, Optional, Sequence, Tuple


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def normalize_angle(angle_rad: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class Pose2D:
    x_m: float
    y_m: float
    yaw_rad: float


@dataclass(frozen=True)
class Waypoint:
    x_m: float
    y_m: float


@dataclass(frozen=True)
class GuidanceCommand:
    surge_mps: float = 0.0
    yaw_rate_rps: float = 0.0
    distance_m: float = math.inf
    heading_error_rad: float = 0.0
    reached: bool = False
    reason: str = "ok"

    @classmethod
    def stopped(cls, reason: str) -> "GuidanceCommand":
        return cls(surge_mps=0.0, yaw_rate_rps=0.0, reason=reason)


@dataclass(frozen=True)
class GuidanceConfig:
    acceptance_radius_m: float = 1.0
    slowdown_radius_m: float = 6.0
    max_surge_mps: float = 1.2
    min_surge_mps: float = 0.15
    max_yaw_rate_rps: float = 0.8
    heading_kp: float = 1.4
    stop_turn_error_rad: float = math.radians(70.0)

    def __post_init__(self) -> None:
        if self.acceptance_radius_m <= 0.0:
            raise ValueError("acceptance_radius_m must be positive")
        if self.slowdown_radius_m <= self.acceptance_radius_m:
            raise ValueError("slowdown_radius_m must exceed acceptance_radius_m")
        if not 0.0 <= self.min_surge_mps <= self.max_surge_mps:
            raise ValueError("surge limits are inconsistent")
        if self.max_yaw_rate_rps <= 0.0 or self.heading_kp <= 0.0:
            raise ValueError("yaw limits and gain must be positive")
        if not 0.0 < self.stop_turn_error_rad <= math.pi:
            raise ValueError("stop_turn_error_rad must be in (0, pi]")


class WaypointMission:
    """Sequential point guidance with conservative speed and heading limits."""

    def __init__(self, config: Optional[GuidanceConfig] = None) -> None:
        self.config = config or GuidanceConfig()
        self._waypoints: Tuple[Waypoint, ...] = ()
        self._index = 0

    @property
    def waypoints(self) -> Sequence[Waypoint]:
        return self._waypoints

    @property
    def current_index(self) -> int:
        return self._index

    @property
    def complete(self) -> bool:
        return bool(self._waypoints) and self._index >= len(self._waypoints)

    @property
    def loaded(self) -> bool:
        return bool(self._waypoints)

    def load(self, waypoints: Iterable[Waypoint]) -> None:
        parsed = tuple(waypoints)
        for waypoint in parsed:
            if not math.isfinite(waypoint.x_m) or not math.isfinite(waypoint.y_m):
                raise ValueError("waypoint coordinates must be finite")
        self._waypoints = parsed
        self._index = 0

    def clear(self) -> None:
        self._waypoints = ()
        self._index = 0

    def step(self, pose: Pose2D) -> GuidanceCommand:
        if not self.loaded:
            return GuidanceCommand.stopped("no_mission")
        if self.complete:
            return GuidanceCommand.stopped("mission_complete")

        while self._index < len(self._waypoints):
            command = self._command_to(pose, self._waypoints[self._index])
            if not command.reached:
                return command
            self._index += 1

        return GuidanceCommand.stopped("mission_complete")

    def _command_to(self, pose: Pose2D, target: Waypoint) -> GuidanceCommand:
        dx = target.x_m - pose.x_m
        dy = target.y_m - pose.y_m
        distance = math.hypot(dx, dy)
        if distance <= self.config.acceptance_radius_m:
            return GuidanceCommand(
                distance_m=distance,
                reached=True,
                reason="waypoint_reached",
            )

        desired_yaw = math.atan2(dy, dx)
        heading_error = normalize_angle(desired_yaw - pose.yaw_rad)
        yaw_rate = clamp(
            self.config.heading_kp * heading_error,
            -self.config.max_yaw_rate_rps,
            self.config.max_yaw_rate_rps,
        )

        if abs(heading_error) >= self.config.stop_turn_error_rad:
            surge = 0.0
        else:
            distance_scale = clamp(
                (distance - self.config.acceptance_radius_m)
                / (self.config.slowdown_radius_m - self.config.acceptance_radius_m),
                0.0,
                1.0,
            )
            requested_surge = self.config.max_surge_mps * distance_scale
            surge = max(self.config.min_surge_mps, requested_surge)
            surge *= max(0.0, math.cos(heading_error))

        return GuidanceCommand(
            surge_mps=surge,
            yaw_rate_rps=yaw_rate,
            distance_m=distance,
            heading_error_rad=heading_error,
            reached=False,
            reason="tracking",
        )


@dataclass(frozen=True)
class SafetyGate:
    """Suppress commands unless autonomy state and navigation data are healthy."""

    max_pose_age_s: float = 0.5

    def __post_init__(self) -> None:
        if self.max_pose_age_s <= 0.0:
            raise ValueError("max_pose_age_s must be positive")

    def apply(
        self,
        command: GuidanceCommand,
        *,
        autonomy_enabled: bool,
        mission_loaded: bool,
        now_s: float,
        pose_received_s: Optional[float],
    ) -> GuidanceCommand:
        reason = self.stop_reason(
            autonomy_enabled=autonomy_enabled,
            mission_loaded=mission_loaded,
            now_s=now_s,
            pose_received_s=pose_received_s,
        )
        return GuidanceCommand.stopped(reason) if reason else command

    def stop_reason(
        self,
        *,
        autonomy_enabled: bool,
        mission_loaded: bool,
        now_s: float,
        pose_received_s: Optional[float],
    ) -> Optional[str]:
        if not autonomy_enabled:
            return "autonomy_disabled"
        if not mission_loaded:
            return "no_mission"
        if pose_received_s is None:
            return "no_pose"
        age_s = now_s - pose_received_s
        if age_s < 0.0 or age_s > self.max_pose_age_s:
            return "stale_pose"
        return None
