import math
import unittest

from boat_control.guidance import (
    GuidanceCommand,
    GuidanceConfig,
    Pose2D,
    SafetyGate,
    Waypoint,
    WaypointMission,
    normalize_angle,
)


class GuidanceTests(unittest.TestCase):
    def test_normalize_angle(self):
        self.assertAlmostEqual(normalize_angle(3.0 * math.pi), -math.pi)
        self.assertAlmostEqual(normalize_angle(-0.25), -0.25)

    def test_turns_without_surge_when_target_is_behind(self):
        mission = WaypointMission()
        mission.load([Waypoint(-10.0, 0.0)])
        command = mission.step(Pose2D(0.0, 0.0, 0.0))
        self.assertEqual(command.surge_mps, 0.0)
        self.assertNotEqual(command.yaw_rate_rps, 0.0)

    def test_advances_waypoints_and_stops_at_end(self):
        mission = WaypointMission(GuidanceConfig(acceptance_radius_m=0.5))
        mission.load([Waypoint(0.0, 0.0), Waypoint(2.0, 0.0)])
        command = mission.step(Pose2D(0.0, 0.0, 0.0))
        self.assertEqual(mission.current_index, 1)
        self.assertGreater(command.surge_mps, 0.0)

        command = mission.step(Pose2D(2.0, 0.0, 0.0))
        self.assertTrue(mission.complete)
        self.assertEqual(command.surge_mps, 0.0)
        self.assertEqual(command.reason, "mission_complete")

    def test_closed_loop_reaches_multiple_waypoints(self):
        config = GuidanceConfig(
            acceptance_radius_m=0.35,
            slowdown_radius_m=3.0,
            max_surge_mps=1.0,
            min_surge_mps=0.1,
            max_yaw_rate_rps=1.0,
        )
        mission = WaypointMission(config)
        mission.load([Waypoint(5.0, 0.0), Waypoint(5.0, 5.0)])
        pose = Pose2D(0.0, 0.0, math.radians(135.0))
        dt = 0.05

        for _ in range(int(40.0 / dt)):
            command = mission.step(pose)
            if mission.complete:
                break
            yaw = normalize_angle(pose.yaw_rad + command.yaw_rate_rps * dt)
            pose = Pose2D(
                pose.x_m + math.cos(yaw) * command.surge_mps * dt,
                pose.y_m + math.sin(yaw) * command.surge_mps * dt,
                yaw,
            )

        self.assertTrue(mission.complete)
        self.assertLess(math.hypot(pose.x_m - 5.0, pose.y_m - 5.0), 0.5)


class SafetyGateTests(unittest.TestCase):
    def setUp(self):
        self.gate = SafetyGate(max_pose_age_s=0.5)
        self.moving = GuidanceCommand(surge_mps=1.0, yaw_rate_rps=0.2)

    def apply(self, **overrides):
        values = dict(
            autonomy_enabled=True,
            mission_loaded=True,
            now_s=10.0,
            pose_received_s=9.8,
        )
        values.update(overrides)
        return self.gate.apply(self.moving, **values)

    def test_allows_healthy_command(self):
        self.assertEqual(self.apply(), self.moving)

    def test_fails_closed_when_autonomy_is_disabled(self):
        command = self.apply(autonomy_enabled=False)
        self.assertEqual((command.surge_mps, command.yaw_rate_rps), (0.0, 0.0))
        self.assertEqual(command.reason, "autonomy_disabled")

    def test_fails_closed_without_pose(self):
        self.assertEqual(self.apply(pose_received_s=None).reason, "no_pose")

    def test_fails_closed_with_stale_or_future_pose(self):
        self.assertEqual(self.apply(pose_received_s=9.0).reason, "stale_pose")
        self.assertEqual(self.apply(pose_received_s=11.0).reason, "stale_pose")


if __name__ == "__main__":
    unittest.main()
