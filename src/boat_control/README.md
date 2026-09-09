# boat_control

This package is the first hardware-independent control slice for the RTU Njord
boat. It follows waypoints in a local metric frame and publishes velocity/yaw
commands. It intentionally does **not** map those commands directly to ESC or RC
values; that responsibility belongs to a separately tested ArduPilot adapter.

## Safety behavior

The output is zero unless all of these are true:

- autonomous mode has explicitly been enabled;
- a non-empty mission has been loaded;
- odometry has been received recently;
- the mission is not complete.

Disabling autonomy publishes an immediate stop command. The periodic controller
also publishes stops while any prerequisite is missing or stale.

## ROS interface

Inputs:

- `/boat/state/odometry` (`nav_msgs/msg/Odometry`), in a local ENU-style metric frame
- `/boat/mission/waypoints` (`nav_msgs/msg/Path`), in that same frame
- `/boat/mode/autonomous` (`std_msgs/msg/Bool`)

Outputs:

- `/boat/cmd_vel_autonomy` (`geometry_msgs/msg/Twist`): `linear.x` in m/s and
  `angular.z` in rad/s
- `/boat/autonomy/status` (`std_msgs/msg/String`)

## Build and test on ROS 2

Place `ai-setup` under a colcon workspace `src` directory, then run:

```bash
colcon build --packages-select boat_control
source install/setup.bash
colcon test --packages-select boat_control
colcon test-result --verbose
ros2 launch boat_control waypoint_controller.launch.py
```

The guidance core itself can be tested without ROS:

```bash
cd boat_control
python3 -m unittest discover -s test -v
```

The default limits in `config/waypoint_controller.yaml` are conservative starting
values, not tuned parameters for the physical vessel.
