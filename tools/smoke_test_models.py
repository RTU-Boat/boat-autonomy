#!/usr/bin/env python3
"""Load every active model and execute one synthetic inference on CPU/MPS/CUDA."""

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--classifier", choices=["ood", "mobile"], default="ood")
    arguments = parser.parse_args()

    from py_aiproc.model_runtime import PerceptionModels

    models = PerceptionModels(
        arguments.model_dir,
        use_ood=arguments.classifier == "ood",
        device=arguments.device,
    )
    depth = np.zeros((384, 640, 3), dtype=np.uint8)
    segmentation = models.segment(depth)
    crop = Image.fromarray(np.zeros((120, 80, 3), dtype=np.uint8))
    classification = models.classify([crop])
    print(
        f"OK device={models.device} classifier={arguments.classifier} "
        f"segments={0 if segmentation.masks is None else len(segmentation.masks)} "
        f"classification={classification[0]}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
