"""Guidance and safety primitives for the RTU autonomous boat."""

from .guidance import (
    GuidanceCommand,
    GuidanceConfig,
    Pose2D,
    SafetyGate,
    Waypoint,
    WaypointMission,
    normalize_angle,
)

__all__ = [
    "GuidanceCommand",
    "GuidanceConfig",
    "Pose2D",
    "SafetyGate",
    "Waypoint",
    "WaypointMission",
    "normalize_angle",
]
