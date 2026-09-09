"""ROS-independent depth and camera geometry utilities.

All public distances use metres and all public angles use radians. Invalid depth
pixels are represented by NaN so they cannot be mistaken for nearby obstacles.
"""

from dataclasses import dataclass
import math
from typing import Iterable, Tuple

import numpy as np


@dataclass(frozen=True)
class MetricDetection:
    class_id: int
    class_name: str
    confidence: float
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    bearing_rad: float
    range_m: float


def depth_to_meters(
    depth: np.ndarray,
    encoding: str,
    *,
    mono8_meters_per_unit: float = 0.125,
    uint16_meters_per_unit: float = 0.001,
) -> np.ndarray:
    """Convert a ROS depth image to float32 metres.

    ZED commonly publishes ``32FC1`` in metres. Many depth cameras publish
    ``16UC1`` in millimetres. The simulator's legacy ``mono8`` format requires
    an explicit scale and defaults to its documented 0.125 m per unit.
    """
    array = np.asarray(depth)
    if array.ndim != 2:
        raise ValueError(f"depth image must be 2-D, got shape {array.shape}")

    normalized = encoding.upper()
    if normalized == "32FC1":
        meters = array.astype(np.float32, copy=True)
    elif normalized in {"16UC1", "MONO16"}:
        if uint16_meters_per_unit <= 0.0:
            raise ValueError("uint16_meters_per_unit must be positive")
        meters = array.astype(np.float32) * float(uint16_meters_per_unit)
    elif normalized in {"8UC1", "MONO8"}:
        if mono8_meters_per_unit <= 0.0:
            raise ValueError("mono8_meters_per_unit must be positive")
        meters = array.astype(np.float32) * float(mono8_meters_per_unit)
    else:
        raise ValueError(f"unsupported depth encoding: {encoding!r}")

    invalid = ~np.isfinite(meters) | (meters <= 0.0)
    meters[invalid] = np.nan
    return meters


def encode_depth_for_segmentation(
    depth_m: np.ndarray,
    *,
    meters_per_unit: float = 0.125,
    maximum_code: int = 255,
) -> np.ndarray:
    """Quantize metric depth into the mono8 representation used for training."""
    if meters_per_unit <= 0.0:
        raise ValueError("meters_per_unit must be positive")
    if not 1 <= maximum_code <= 255:
        raise ValueError("maximum_code must be within [1, 255]")

    source = np.asarray(depth_m, dtype=np.float32)
    if source.ndim != 2:
        raise ValueError(f"depth image must be 2-D, got shape {source.shape}")
    valid = np.where(np.isfinite(source) & (source > 0.0), source, 0.0)
    quantized = np.rint(valid / meters_per_unit)
    return np.clip(quantized, 0, maximum_code).astype(np.uint8)


def estimate_mask_range(
    depth_m: np.ndarray,
    mask: np.ndarray,
    *,
    percentile: float = 40.0,
    minimum_range_m: float = 0.05,
    maximum_range_m: float = 100.0,
) -> float:
    """Estimate object range from valid depth pixels inside a segmentation mask."""
    depth_array = np.asarray(depth_m, dtype=np.float32)
    mask_array = np.asarray(mask, dtype=bool)
    if depth_array.shape != mask_array.shape:
        raise ValueError("depth and mask shapes must match")
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be within [0, 100]")
    if minimum_range_m < 0.0 or maximum_range_m <= minimum_range_m:
        raise ValueError("range limits are inconsistent")

    values = depth_array[mask_array]
    values = values[
        np.isfinite(values)
        & (values >= minimum_range_m)
        & (values <= maximum_range_m)
    ]
    if values.size == 0:
        return math.nan
    return float(np.percentile(values, percentile))


def bearing_from_pixel(
    pixel_x: float,
    image_width: int,
    horizontal_fov_rad: float,
) -> float:
    """Return horizontal optical bearing using a pinhole-camera approximation."""
    if image_width <= 0:
        raise ValueError("image_width must be positive")
    if not 0.0 < horizontal_fov_rad < math.pi:
        raise ValueError("horizontal_fov_rad must be within (0, pi)")
    focal_length_px = image_width / (2.0 * math.tan(horizontal_fov_rad / 2.0))
    optical_center_px = (image_width - 1.0) / 2.0
    return math.atan2(pixel_x - optical_center_px, focal_length_px)


def polygon_bounds(
    polygon: Iterable[Iterable[float]],
    image_width: int,
    image_height: int,
) -> Tuple[int, int, int, int]:
    """Return clipped inclusive-exclusive bounds for an image polygon."""
    points = np.asarray(tuple(polygon), dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
        raise ValueError("polygon must contain at least three x/y points")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    if not np.all(np.isfinite(points)):
        raise ValueError("polygon points must be finite")

    x_min = int(np.clip(np.floor(points[:, 0].min()), 0, image_width - 1))
    y_min = int(np.clip(np.floor(points[:, 1].min()), 0, image_height - 1))
    x_max = int(np.clip(np.ceil(points[:, 0].max()) + 1, 1, image_width))
    y_max = int(np.clip(np.ceil(points[:, 1].max()) + 1, 1, image_height))
    return x_min, y_min, x_max, y_max
