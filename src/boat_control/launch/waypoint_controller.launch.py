from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
import os


def generate_launch_description():
    package_share = get_package_share_directory("boat_control")
    parameters = os.path.join(package_share, "config", "waypoint_controller.yaml")
    return LaunchDescription(
        [
            Node(
                package="boat_control",
                executable="waypoint_controller",
                name="waypoint_controller",
                output="screen",
                parameters=[parameters],
            )
        ]
    )
