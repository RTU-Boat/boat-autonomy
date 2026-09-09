"""Simple top-down viewer for metric perception detections."""

import math

import cv2
from detectionmessage.msg import DetectionMessageList
import numpy as np
import rclpy
from rclpy.node import Node


COLORS = [(0, 255, 0)] * 6 + [(0, 0, 255)]
LABELS = ["R", "G", "N", "S", "E", "W", "O"]


class RadarSubscriber(Node):
    def __init__(self):
        super().__init__("perception_viewer")
        self.declare_parameter("input_topic", "ai_output")
        self.declare_parameter("maximum_range_m", 20.0)
        self.subscription = self.create_subscription(
            DetectionMessageList,
            self.get_parameter("input_topic").value,
            self.callback,
            10,
        )
        self.image = np.zeros((500, 500, 3), dtype=np.uint8)

    def callback(self, message):
        height, width = self.image.shape[:2]
        origin = (width // 2, height - 1)
        maximum_range = float(self.get_parameter("maximum_range_m").value)
        self.image.fill(0)
        for range_m in range(5, int(maximum_range) + 1, 5):
            radius = int(range_m / maximum_range * height)
            cv2.circle(self.image, origin, radius, (0, 80, 0), 1)
            cv2.putText(
                self.image,
                f"{range_m}m",
                (origin[0] + 4, max(12, origin[1] - radius)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 180, 0),
                1,
            )

        for target in message.detections:
            if not math.isfinite(target.range_m):
                continue
            distance_px = min(target.range_m, maximum_range) / maximum_range * height
            x = int(origin[0] + math.sin(target.bearing_rad) * distance_px)
            y = int(origin[1] - math.cos(target.bearing_rad) * distance_px)
            class_id = target.class_id if 0 <= target.class_id < len(COLORS) else 6
            cv2.circle(self.image, (x, y), 7, COLORS[class_id], -1)
            cv2.putText(
                self.image,
                LABELS[class_id],
                (x + 8, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                COLORS[class_id],
                2,
            )
        cv2.imshow("Perception viewer", self.image)
        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = RadarSubscriber()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
