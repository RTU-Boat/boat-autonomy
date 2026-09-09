#!/usr/bin/env python3
"""Synchronized RGB/depth perception node."""

import math
import os
from pathlib import Path
import time

import cv2
from cv_bridge import CvBridge
from detectionmessage.msg import DetectionMessage, DetectionMessageList
from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
from PIL import Image as PILImage
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from py_aiproc.model_runtime import PerceptionModels
from py_aiproc.perception_core import (
    MetricDetection,
    bearing_from_pixel,
    depth_to_meters,
    encode_depth_for_segmentation,
    estimate_mask_range,
    polygon_bounds,
)


class AiRunner(Node):
    def __init__(self):
        super().__init__("ai_publisher")
        default_model_dir = os.environ.get("BOAT_MODEL_DIR", "")
        self.declare_parameter("model_dir", default_model_dir)
        self.declare_parameter("rgb_topic", "rgb")
        self.declare_parameter("depth_topic", "depth")
        self.declare_parameter("output_topic", "ai_output")
        self.declare_parameter("annotated_topic", "ai_rgb_output")
        self.declare_parameter("device", "auto")
        self.declare_parameter("use_ood", True)
        self.declare_parameter("use_quantized", False)
        self.declare_parameter("output_annotated_rgb", True)
        self.declare_parameter("minimum_confidence", 0.9)
        self.declare_parameter("ood_threshold", 7.5)
        self.declare_parameter("minimum_box_size_px", 10)
        self.declare_parameter("horizontal_fov_deg", 90.0)
        self.declare_parameter("mono8_meters_per_unit", 0.125)
        self.declare_parameter("uint16_meters_per_unit", 0.001)
        self.declare_parameter("segmentation_meters_per_unit", 0.125)
        self.declare_parameter("range_percentile", 40.0)
        self.declare_parameter("minimum_range_m", 0.05)
        self.declare_parameter("maximum_range_m", 100.0)
        self.declare_parameter("sync_queue_size", 5)
        self.declare_parameter("sync_slop_seconds", 0.08)

        model_dir = self.get_parameter("model_dir").value
        if not model_dir:
            raise RuntimeError(
                "model_dir is required; pass --ros-args -p model_dir:=/path/to/models "
                "or set BOAT_MODEL_DIR"
            )
        self.bridge = CvBridge()
        self.processing = False
        self.output_annotated = self.get_parameter("output_annotated_rgb").value
        self.minimum_box_size = self.get_parameter("minimum_box_size_px").value
        self.horizontal_fov_rad = math.radians(
            self.get_parameter("horizontal_fov_deg").value
        )
        self.mono8_scale = self.get_parameter("mono8_meters_per_unit").value
        self.uint16_scale = self.get_parameter("uint16_meters_per_unit").value
        self.segmentation_scale = self.get_parameter(
            "segmentation_meters_per_unit"
        ).value
        self.range_percentile = self.get_parameter("range_percentile").value
        self.minimum_range = self.get_parameter("minimum_range_m").value
        self.maximum_range = self.get_parameter("maximum_range_m").value

        self.models = PerceptionModels(
            Path(model_dir),
            use_ood=self.get_parameter("use_ood").value,
            use_quantized=self.get_parameter("use_quantized").value,
            ood_threshold=self.get_parameter("ood_threshold").value,
            minimum_confidence=self.get_parameter("minimum_confidence").value,
            device=self.get_parameter("device").value,
        )
        self.detection_publisher = self.create_publisher(
            DetectionMessageList, self.get_parameter("output_topic").value, 10
        )
        self.image_publisher = self.create_publisher(
            Image, self.get_parameter("annotated_topic").value, 10
        )
        self.rgb_subscriber = Subscriber(
            self,
            Image,
            self.get_parameter("rgb_topic").value,
            qos_profile=qos_profile_sensor_data,
        )
        self.depth_subscriber = Subscriber(
            self,
            Image,
            self.get_parameter("depth_topic").value,
            qos_profile=qos_profile_sensor_data,
        )
        self.synchronizer = ApproximateTimeSynchronizer(
            [self.rgb_subscriber, self.depth_subscriber],
            queue_size=self.get_parameter("sync_queue_size").value,
            slop=self.get_parameter("sync_slop_seconds").value,
        )
        self.synchronizer.registerCallback(self.synchronized_callback)
        self.get_logger().info(
            f"Perception ready on {self.models.device}; models={Path(model_dir).resolve()}"
        )

    def synchronized_callback(self, rgb_message, depth_message):
        if self.processing:
            self.get_logger().warning("Dropping synchronized frame while inference is busy")
            return
        self.processing = True
        started = time.monotonic()
        try:
            rgb = self.bridge.imgmsg_to_cv2(rgb_message, desired_encoding="bgr8")
            raw_depth = self.bridge.imgmsg_to_cv2(
                depth_message, desired_encoding="passthrough"
            )
            if raw_depth.ndim == 3:
                raw_depth = raw_depth[:, :, 0]
            depth_m = depth_to_meters(
                raw_depth,
                depth_message.encoding,
                mono8_meters_per_unit=self.mono8_scale,
                uint16_meters_per_unit=self.uint16_scale,
            )
            detections, annotated = self.run_inference(rgb, depth_m)
            output = DetectionMessageList()
            output.header = rgb_message.header
            for item in detections:
                message = DetectionMessage()
                message.class_id = item.class_id
                message.class_name = item.class_name
                message.confidence = item.confidence
                message.x_min = item.x_min
                message.y_min = item.y_min
                message.x_max = item.x_max
                message.y_max = item.y_max
                message.bearing_rad = item.bearing_rad
                message.range_m = item.range_m
                output.detections.append(message)
            self.detection_publisher.publish(output)
            if self.output_annotated:
                image_message = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
                image_message.header = rgb_message.header
                self.image_publisher.publish(image_message)
            elapsed_ms = (time.monotonic() - started) * 1000.0
            self.get_logger().debug(
                f"Published {len(detections)} detections in {elapsed_ms:.1f} ms"
            )
        except Exception as error:  # keep the ROS process alive after a bad frame
            self.get_logger().error(f"Perception frame failed: {error}")
        finally:
            self.processing = False

    def run_inference(self, rgb, depth_m):
        height, width = rgb.shape[:2]
        resized_depth = cv2.resize(
            depth_m, (width, height), interpolation=cv2.INTER_NEAREST
        )
        depth_codes = encode_depth_for_segmentation(
            resized_depth, meters_per_unit=self.segmentation_scale
        )
        segmentation = self.models.segment(cv2.cvtColor(depth_codes, cv2.COLOR_GRAY2BGR))
        annotated = rgb.copy()
        if segmentation.masks is None:
            return [], annotated

        candidates = []
        pil_crops = []
        for raw_polygon in segmentation.masks.xy:
            try:
                bounds = polygon_bounds(raw_polygon, width, height)
            except ValueError:
                continue
            x_min, y_min, x_max, y_max = bounds
            if (
                x_max - x_min < self.minimum_box_size
                or y_max - y_min < self.minimum_box_size
            ):
                continue
            polygon = np.rint(raw_polygon).astype(np.int32)
            polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
            polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
            full_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(full_mask, [polygon], 255)
            crop = rgb[y_min:y_max, x_min:x_max]
            crop_mask = full_mask[y_min:y_max, x_min:x_max]
            masked_crop = cv2.bitwise_and(crop, crop, mask=crop_mask)
            pil_crops.append(
                PILImage.fromarray(cv2.cvtColor(masked_crop, cv2.COLOR_BGR2RGB))
            )
            candidates.append((bounds, full_mask.astype(bool)))

        classifications = self.models.classify(pil_crops)
        detections = []
        for ((x_min, y_min, x_max, y_max), mask), classification in zip(
            candidates, classifications
        ):
            class_id, label, confidence = classification
            center_x = (x_min + x_max - 1) / 2.0
            range_m = estimate_mask_range(
                resized_depth,
                mask,
                percentile=self.range_percentile,
                minimum_range_m=self.minimum_range,
                maximum_range_m=self.maximum_range,
            )
            detection = MetricDetection(
                class_id=class_id,
                class_name=label,
                confidence=confidence,
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                bearing_rad=bearing_from_pixel(
                    center_x, width, self.horizontal_fov_rad
                ),
                range_m=range_m,
            )
            detections.append(detection)
            color = (0, 0, 255) if label == "obstacle" else (0, 255, 0)
            cv2.rectangle(annotated, (x_min, y_min), (x_max, y_max), color, 2)
            cv2.putText(
                annotated,
                f"{label} {confidence:.2f} {range_m:.1f}m",
                (x_min, max(15, y_min - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
        return detections, annotated


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = AiRunner()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
