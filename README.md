# RTU Boat Autonomy

ROS 2 perception, guidance, and control software for the RTU autonomous
surface vessel being developed for the 2027 Njord Challenge.

This repository is an active prototype. The guidance core has automated tests,
but the complete Unity-to-ROS-to-ArduPilot system has not yet been integrated or
approved for unattended operation on the physical vessel.

## Repository layout

```text
boat-autonomy/
├── models/                 Trained perception weights and OOD statistics
├── src/
│   ├── boat_control/       Tested waypoint guidance and its ROS 2 adapter
│   ├── detectionmessage/   Custom perception message definitions
│   ├── py_aiproc/          YOLO segmentation and object classification
│   ├── py_fakedata/        Recorded RGB/depth publisher for development
│   └── py_detectionmessage Legacy duplicate; scheduled for removal
└── requirements.txt        Non-ROS Python dependencies
```

The Unity simulator is intentionally maintained in the separate
`Boat-Sim-Unity` repository.

## Supported baseline

The existing code was developed against:

- Ubuntu 22.04
- ROS 2 Humble
- Python 3.10
- an NVIDIA CUDA-capable GPU for real-time perception

The current Unity project contains a standalone Windows x86-64 Ros2ForUnity
Humble asset. Use Windows 10/11 x64 to reproduce that setup. ROS 2 Humble
reaches end of support in May 2027, so migration will be evaluated after the
current stack is reproducible.

## System prerequisites

Install ROS 2 Humble Desktop on Ubuntu 22.04, then install the workspace tools
and ROS-side runtime dependencies:

```bash
sudo apt update
sudo apt install \
  python3-colcon-common-extensions \
  python3-pip \
  python3-rosdep \
  python3-venv \
  ros-humble-cv-bridge \
  ros-humble-geometry-msgs \
  ros-humble-nav-msgs \
  ros-humble-std-msgs
```

Initialize `rosdep` once on a new machine. If it was initialized previously,
skip the first command:

```bash
sudo rosdep init
rosdep update
```

## Python environment

ROS Python extensions must remain visible inside the virtual environment, so
create it with `--system-site-packages`:

```bash
cd /path/to/boat-autonomy
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

For an NVIDIA computer, install the appropriate CUDA build of PyTorch using the
command from <https://pytorch.org/get-started/locally/>. Then install the
remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

Verify whether PyTorch can see the GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Build the ROS workspace

From the repository root:

```bash
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

Generated `build/`, `install/`, and `log/` directories must not be committed.

## Run tests

Run all ROS package tests:

```bash
colcon test
colcon test-result --verbose
```

The guidance core can also be tested without ROS:

```bash
cd src/boat_control
PYTHONPATH=. python -m unittest discover -s test -v
```

## ROS interfaces

### Perception

`py_aiproc` currently subscribes to:

- `rgb` (`sensor_msgs/msg/Image`)
- `depth` (`sensor_msgs/msg/Image`)

It publishes:

- `ai_output` (`detectionmessage/msg/DetectionMessageList`)
- `ai_rgb_output` (`sensor_msgs/msg/Image`)

The current perception node still has placeholder model paths and does not
synchronize RGB and depth frames. It must be corrected before its distances are
used for vessel control.

### Waypoint guidance

`boat_control` subscribes to:

- `/boat/state/odometry` (`nav_msgs/msg/Odometry`)
- `/boat/mission/waypoints` (`nav_msgs/msg/Path`)
- `/boat/mode/autonomous` (`std_msgs/msg/Bool`)

It publishes:

- `/boat/cmd_vel_autonomy` (`geometry_msgs/msg/Twist`)
- `/boat/autonomy/status` (`std_msgs/msg/String`)

The controller fails closed: movement is suppressed when autonomy is disabled,
the mission is missing, or odometry is absent or stale. Its output uses SI
units and must pass through a separate safety supervisor and ArduPilot adapter;
it must never be connected directly to ESC values.

Start it with:

```bash
ros2 launch boat_control waypoint_controller.launch.py
```

## Model files

The `models/` directory currently contains:

- `segmentation.pt`: YOLO segmentation model
- `resnet_best.pth`: ResNet18 classifier/OOD model
- `resnet_quantized.pth`: quantized ResNet18 variant
- `mobile_best.pth`: MobileNetV3 classifier
- `class_means.npy`, `precision.npy`, `ood_threshold.npy`: OOD statistics

Model artifacts should be tracked using Git LFS rather than ordinary Git:

```bash
git lfs install
git lfs track "models/*.pt" "models/*.pth" "models/*.npy"
```

Commit the generated `.gitattributes` file with the repository.

## Current integration blockers

Before an end-to-end simulation can run, the project still needs:

1. configurable model and input-data paths;
2. timestamp-synchronized RGB/depth processing with preserved metric units;
3. a Unity bridge publishing camera data and boat odometry;
4. a Unity subscriber applying `/boat/cmd_vel_autonomy` to the simulated boat;
5. a state estimator and mission manager;
6. a safety supervisor and ArduPilot/MAVLink adapter;
7. recorded-data, simulator, hardware-in-loop, and water-test acceptance tests.

## Safety

Never test autonomous motor commands with propellers exposed or the vessel
unrestrained. Initial physical testing must use verified RC takeover, physical
and remote kill switches, a command watchdog, neutral-on-process-exit behavior,
and an operator ready to intervene.

## License

Project licensing has not yet been standardized. Do not redistribute the code or
model artifacts until the team selects and documents a repository-wide license.
