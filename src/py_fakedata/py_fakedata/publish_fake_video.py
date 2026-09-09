"""Publish timestamp-matched recorded RGB and depth images."""

from pathlib import Path

from cv_bridge import CvBridge
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Header


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".exr"}


def matched_frames(rgb_folder, depth_folder):
    rgb_files = {
        path.stem: path
        for path in Path(rgb_folder).expanduser().glob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    depth_files = {
        path.stem: path
        for path in Path(depth_folder).expanduser().glob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    stems = sorted(rgb_files.keys() & depth_files.keys(), key=_natural_key)
    return [(rgb_files[stem], depth_files[stem]) for stem in stems]


def _natural_key(value):
    return (0, int(value)) if value.isdigit() else (1, value)


def depth_encoding(image):
    if image.ndim != 2:
        raise ValueError(f"depth frame must be single-channel, got {image.shape}")
    if image.dtype == np.uint8:
        return "mono8"
    if image.dtype == np.uint16:
        return "16UC1"
    if image.dtype == np.float32:
        return "32FC1"
    raise ValueError(f"unsupported depth dtype: {image.dtype}")


class ImagePublisher(Node):
    def __init__(self):
        super().__init__("recorded_image_publisher")
        self.declare_parameter("rgb_folder", "")
        self.declare_parameter("depth_folder", "")
        self.declare_parameter("rgb_topic", "rgb")
        self.declare_parameter("depth_topic", "depth")
        self.declare_parameter("frame_id", "camera_link")
        self.declare_parameter("rate_hz", 10.0)
        self.declare_parameter("loop", True)

        rgb_folder = self.get_parameter("rgb_folder").value
        depth_folder = self.get_parameter("depth_folder").value
        if not rgb_folder or not depth_folder:
            raise RuntimeError("rgb_folder and depth_folder parameters are required")
        self.frames = matched_frames(rgb_folder, depth_folder)
        if not self.frames:
            raise RuntimeError(
                "no RGB/depth image pairs with matching filenames were found"
            )
        rate_hz = float(self.get_parameter("rate_hz").value)
        if rate_hz <= 0.0:
            raise ValueError("rate_hz must be positive")

        self.publisher_rgb = self.create_publisher(
            Image, self.get_parameter("rgb_topic").value, 10
        )
        self.publisher_depth = self.create_publisher(
            Image, self.get_parameter("depth_topic").value, 10
        )
        self.bridge = CvBridge()
        self.index = 0
        self.timer = self.create_timer(1.0 / rate_hz, self.timer_callback)
        self.get_logger().info(f"Loaded {len(self.frames)} matched recorded frames")

    def timer_callback(self):
        if self.index >= len(self.frames):
            if self.get_parameter("loop").value:
                self.index = 0
            else:
                self.timer.cancel()
                self.get_logger().info("Finished recorded frames")
                return

        rgb_path, depth_path = self.frames[self.index]
        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if rgb is None or depth is None:
            self.get_logger().error(f"Could not read pair: {rgb_path}, {depth_path}")
            self.index += 1
            return

        try:
            encoding = depth_encoding(depth)
        except ValueError as error:
            self.get_logger().error(f"Skipping {depth_path}: {error}")
            self.index += 1
            return

        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.get_parameter("frame_id").value
        rgb_message = self.bridge.cv2_to_imgmsg(rgb, encoding="bgr8")
        depth_message = self.bridge.cv2_to_imgmsg(depth, encoding=encoding)
        rgb_message.header = header
        depth_message.header = header
        self.publisher_rgb.publish(rgb_message)
        self.publisher_depth.publish(depth_message)
        self.get_logger().debug(f"Published {rgb_path.name} / {depth_path.name}")
        self.index += 1


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ImagePublisher()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
