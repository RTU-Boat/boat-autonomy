"""Launch the perception node with its default parameter file."""

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import os


def generate_launch_description():
    package_share = get_package_share_directory("py_aiproc")
    default_config = os.path.join(package_share, "config", "perception.yaml")
    return LaunchDescription(
        [
            DeclareLaunchArgument("config", default_value=default_config),
            DeclareLaunchArgument("model_dir"),
            Node(
                package="py_aiproc",
                executable="ai",
                name="ai_publisher",
                output="screen",
                parameters=[
                    LaunchConfiguration("config"),
                    {"model_dir": LaunchConfiguration("model_dir")},
                ],
            ),
        ]
    )
