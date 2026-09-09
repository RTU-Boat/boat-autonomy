from glob import glob
from setuptools import find_packages, setup


package_name = "boat_control"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=("test",)),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="RTU Boat Team",
    maintainer_email="maintainer@example.com",
    description="Fail-closed waypoint guidance for the RTU Njord ASV.",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "waypoint_controller = boat_control.waypoint_controller_node:main",
        ],
    },
)
