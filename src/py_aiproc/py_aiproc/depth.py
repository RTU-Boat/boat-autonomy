"""Decode aligned depth into the network input and optical-axis metres."""
import numpy as np


def decode(raw, encoding):
    if encoding in ("8UC1", "mono8"):
        return raw, raw.astype(np.float32) * 0.25
    if encoding == "16UC1":
        metres = raw.astype(np.float32) * 0.001
    elif encoding == "32FC1":
        metres = np.where(np.isfinite(raw) & (raw > 0), raw, 0).astype(np.float32)
    else:
        raise ValueError(f"Unsupported depth encoding {encoding}")
    segmentation = np.clip(np.rint(metres / 0.25), 0, 255).astype(np.uint8)
    return segmentation, metres
