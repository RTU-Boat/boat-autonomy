#!/usr/bin/env python3
import rclpy
import time
from rclpy.node import Node
from sensor_msgs.msg import Image
from message_filters import Subscriber, TimeSynchronizer
import csv
import math
from py_aiproc.depth import decode
from cv_bridge import CvBridge
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image as PILImage
from ultralytics import YOLO
from torchvision import transforms, models
from torchvision.transforms import functional as TF
from pathlib import Path
from detectionmessage.msg import DetectionMessage, DetectionMessageList




# General
USE_OOD = True  # Which AI to use (True: ResNet18 + Mahalanobis, False: MobileNetV3 classifier only)
OUTPUT_RGB = True  # If False, skip drawing/publishing annotated RGB
USE_HALF = False  # Not implemented
USE_QUANTIZED = False  # Use quantized model
MIN_CONFIDENCE = 0.9

# Segmentation
DEPTH_EXPECTED_SHAPE = (384, 640)
MIN_BOX_SIZE = 10
YOLO_WEIGHTS = "segmentation.pt"

# OOD / classifier config
OOD_THRESHOLD = 7.5
OOD_CLASS_MEANS = Path("class_means.npy")
OOD_PRECISION = Path("precision.npy")
OOD_EMBED_DIM = 128

OOD_WEIGHTS = Path("resnet_best.pth")  # ResNet18
OOD_WEIGHTS_QUANT = Path("resnet_quantized.pth")

CLS_WEIGHTS = Path("mobile_best.pth")  # MobileNetV3
CLS_WEIGHTS_QUANT = Path("mobile_quantized.pth")

OOD_CLASS_NAMES = ["east", "green", "north", "red", "south", "west"]
CLS_CLASS_NAMES = ["east", "green", "north", "obstacle", "red", "south", "west"]
CLS_TO_IDX = [4,1,2,6,0,3,5]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE = 224 if USE_OOD else 160
    
class PadToSquare:
    def __init__(self, fill=0):
        self.fill = fill

    def __call__(self, img):
        w, h = img.size
        if w == h:
            return img
        size = max(w, h)
        pad_w = size - w
        pad_h = size - h
        left = pad_w // 2
        right = pad_w - left
        top = pad_h // 2
        bottom = pad_h - top
        return TF.pad(img, (left, top, right, bottom), fill=self.fill)

class FastOODNet(torch.nn.Module):
    def __init__(self, num_classes=2, embed_dim=128):
        super().__init__()
        backbone = models.resnet18(weights=None)
        self.backbone = torch.nn.Sequential(*list(backbone.children())[:-1])
        self.proj = torch.nn.Linear(512, embed_dim)
        self.classifier = torch.nn.Linear(embed_dim, num_classes)

    def forward(self, x, return_features=False):
        f = self.backbone(x).flatten(1)
        z = self.proj(f)
        logits = self.classifier(z)
        if return_features:
            return logits, z
        return logits


class MobileNetClassifier(torch.nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        backbone = models.mobilenet_v3_small(weights=None)
        self.features = backbone.features
        self.pool = backbone.avgpool
        in_dim = backbone.classifier[0].in_features  # 576
        self.classifier = torch.nn.Linear(in_dim, num_classes)

    def forward(self, x):
        f = self.features(x)
        f = self.pool(f).flatten(1)
        logits = self.classifier(f)
        return logits


def build_transform():
    return transforms.Compose(
        [
            PadToSquare(),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

def mahalanobis_batch(features: np.ndarray, class_means: dict, precision: np.ndarray):
    dists = []
    for m in class_means.values():
        diff = features - m
        d = np.sqrt(np.sum(diff * diff * precision, axis=1))
        dists.append(d)
    return np.stack(dists, axis=1)


class AiRunner(Node):
    def __init__(self):
        super().__init__("ai_publisher")

        self.rgb_subscription = Subscriber(self, Image, "rgb")
        self.dep_subscription = Subscriber(self, Image, "depth")
        self.sync = TimeSynchronizer([self.rgb_subscription, self.dep_subscription], 5)
        self.sync.registerCallback(self.process_pair)
        self.publisher = self.create_publisher(DetectionMessageList, "ai_output", 10)
        self.im_publisher = self.create_publisher(Image, "ai_rgb_output", 10)
        self.model_dir = Path(self.declare_parameter("model_dir", "models").value)
        self.horizontal_fov = self.declare_parameter("horizontal_fov_deg", 90.0).value
        if not 0 < self.horizontal_fov < 180:
            raise ValueError("horizontal_fov_deg must be between 0 and 180")
        log_path = self.declare_parameter("detections_csv", "").value
        self.log_file = open(log_path, "x", newline="") if log_path else None
        if self.log_file:
            self.log = csv.writer(self.log_file)
            self.log.writerow(["sec", "nsec", "label", "bearing_rad", "depth_m"])

        self.bridge = CvBridge()
        self.get_logger().info("AI Publisher Node has been started.")

        self.yolo = YOLO(str(self.model_dir / YOLO_WEIGHTS))

        self.transform = build_transform()
        if USE_OOD:
            ood_path = OOD_WEIGHTS_QUANT if USE_QUANTIZED else OOD_WEIGHTS
            ood_state = torch.load(self.model_dir / ood_path, map_location="cpu")
            
            self.ood_model = FastOODNet(num_classes=len(OOD_CLASS_NAMES), embed_dim=OOD_EMBED_DIM)
            if USE_QUANTIZED:
                import torch.quantization as tq
                self.ood_model = tq.quantize_dynamic(self.ood_model, {torch.nn.Linear}, dtype=torch.qint8)   
                
            self.ood_model.load_state_dict(ood_state, strict=True)
            self.ood_model.to(DEVICE).eval()
            self.class_names = OOD_CLASS_NAMES
            self.class_means = np.load(self.model_dir / OOD_CLASS_MEANS, allow_pickle=True).item()
            self.precision = np.load(self.model_dir / OOD_PRECISION)
            self.threshold = float(OOD_THRESHOLD)
        else:
            cls_state = torch.load(self.model_dir / CLS_WEIGHTS, map_location="cpu")
            self.ood_model = MobileNetClassifier(num_classes=len(CLS_CLASS_NAMES))
            if USE_QUANTIZED:
                import torch.quantization as tq
                self.ood_model = tq.quantize_dynamic(self.ood_model, {torch.nn.Linear}, dtype=torch.qint8)   
                
            self.ood_model.load_state_dict(cls_state["model_state"], strict=True)
            self.ood_model.to(DEVICE).eval()
            self.class_names = CLS_CLASS_NAMES
            self.class_means = None
            self.precision = None
            self.threshold = None
 
    def process_pair(self, rgb_msg, depth_msg):
        if rgb_msg.header.frame_id != depth_msg.header.frame_id:
            self.get_logger().error("RGB and aligned depth frame IDs differ")
            return
        rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="bgr8")
        raw = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        try:
            segmentation, metres = decode(raw, depth_msg.encoding)
        except ValueError as exc:
            self.get_logger().error(str(exc))
            return
        results, outimg = self.run_ai2(rgb, segmentation, metres)
        header = rgb_msg.header
        if self.log_file:
            stamp = (header.stamp.sec, header.stamp.nanosec)
            self.log.writerow([*stamp, "frame", "", ""])
            fx = rgb.shape[1] / (2 * math.tan(math.radians(self.horizontal_fov) / 2))
            for _, label, x1, x2, depth in results:
                bearing = math.atan(((x1 + x2) / 2 - rgb.shape[1] / 2) / fx)
                self.log.writerow([*stamp, label, bearing, depth])
            self.log_file.flush()

        detections = DetectionMessageList()
        for result in results:
            detection = DetectionMessage()
            detection.class_id = result[0]
            detection.class_name = result[1]
            detection.x_min = result[2]
            detection.x_max = result[3]
            detection.depth = float(result[4])
            detections.messages.append(detection)

        self.publisher.publish(detections)
        if OUTPUT_RGB:
            if outimg is not None:
                ros_image_rgb = self.bridge.cv2_to_imgmsg(outimg, encoding="bgr8")
            else:
                ros_image_rgb = self.bridge.cv2_to_imgmsg(rgb, encoding="bgr8")
            ros_image_rgb.header = header
            self.im_publisher.publish(ros_image_rgb)

    def destroy_node(self):
        if self.log_file:
            self.log_file.close()
        return super().destroy_node()

    def run_ai2(self, rgb_image, dep_image, metres):
        t0 = time.time()
        img_h, img_w = rgb_image.shape[:2]
        dep_up = cv2.resize(dep_image, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
        dep_bgr = cv2.cvtColor(dep_up, cv2.COLOR_GRAY2BGR)
        results = self.yolo.predict(dep_bgr, verbose=False)
        t_depth = time.time()

        vis = rgb_image.copy() if OUTPUT_RGB else None
        if results[0].masks is None or len(results[0].masks) == 0:
            return [], vis

        mask_polys = results[0].masks.xy
        det_info = []
        crops = []
        metas = []
        dep_for_depth = cv2.resize(metres, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

        for poly in mask_polys:
            if poly is None or len(poly) < 3:
                continue

            poly = np.array(poly, dtype=np.float32)
            poly[:, 0] = np.clip(poly[:, 0], 0, img_w - 1)
            poly[:, 1] = np.clip(poly[:, 1], 0, img_h - 1)

            x1 = int(np.floor(poly[:, 0].min()))
            y1 = int(np.floor(poly[:, 1].min()))
            x2 = int(np.ceil(poly[:, 0].max()))
            y2 = int(np.ceil(poly[:, 1].max()))
            if x2 - x1 < MIN_BOX_SIZE or y2 - y1 < MIN_BOX_SIZE:
                continue
            
            crop = rgb_image[y1:y2, x1:x2]
            crop_h, crop_w = crop.shape[:2]
            if crop_h == 0 or crop_w == 0:
                continue

            pts = np.round(poly).astype(np.int32)
            pts[:, 0] = np.clip(pts[:, 0] - x1, 0, crop_w - 1)
            pts[:, 1] = np.clip(pts[:, 1] - y1, 0, crop_h - 1)
            pts = pts.reshape((-1, 1, 2))

            mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 255)
            masked_crop = cv2.bitwise_and(crop, crop, mask=mask)

            crop_pil = PILImage.fromarray(cv2.cvtColor(masked_crop, cv2.COLOR_BGR2RGB))
            tensor = self.transform(crop_pil)
            crops.append(tensor)
            metas.append((x1, y1, x2, y2, poly.copy()))

        if not crops:
            return [], vis

        inputs = torch.stack(crops).to(DEVICE)
        if USE_QUANTIZED:
            inputs = inputs.float()
        t_prep = time.time()
        with torch.no_grad():
            if USE_OOD:
                logits, feats = self.ood_model(inputs, return_features=True)
                probs = F.softmax(logits, dim=1)
                dists = mahalanobis_batch(feats.cpu().numpy(), self.class_means, self.precision)
                min_dists = dists.min(axis=1)
                best_conf, best_idx = probs.max(dim=1)
            else:
                logits = self.ood_model(inputs)
                probs = F.softmax(logits, dim=1)
                min_dists = None
                best_conf, best_idx = probs.max(dim=1)
        t_rgb = time.time()

        for i, (x1, y1, x2, y2, poly) in enumerate(metas):
            conf = float(best_conf[i].item())
            idx = int(best_idx[i].item())
            label = self.class_names[idx] if 0 <= idx < len(self.class_names) else str(idx)

            if USE_OOD:
                if min_dists[i] > self.threshold or conf < MIN_CONFIDENCE:
                    label = "obstacle"
                    idx = 6
            else:
                if conf < MIN_CONFIDENCE:
                    label = "obstacle"
                    idx = 6
                idx = CLS_TO_IDX[idx]

            if OUTPUT_RGB:
                color = (0, 255, 0) if label != "obstacle" else (0, 0, 255)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                cv2.putText(vis, f"{label} {conf:.2f}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # depth estimate from mask region (nearest-ish)
            pts_rescaled = np.round(poly).astype(np.int32)
            mask_depth = np.zeros(dep_for_depth.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask_depth, [pts_rescaled], 255)
            depth_values = dep_for_depth[mask_depth.astype(bool)]
            depth_values = depth_values[depth_values > 0]
            if depth_values.size > 0:
                avg_depth = float(np.percentile(depth_values, 40))
            else:
                avg_depth = float("nan")

            det_info.append([idx, label, int(x1), int(x2), float(avg_depth)])
        t_depthc = time.time()
        if OUTPUT_RGB and vis is not None:
            txt = f"depth:{(t_depth - t0)*1000:.1f}ms  prep:{(t_prep - t_depth)*1000:.1f}ms  rgb:{(t_rgb - t_prep)*1000:.1f}ms calc:{(t_depthc - t_rgb)*1000:.1f}ms"
            cv2.putText(vis, txt, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)

        return det_info, vis


def main(args=None):
    rclpy.init(args=args)
    node = AiRunner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
