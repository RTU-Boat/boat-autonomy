#!/usr/bin/env python3
import rclpy
import time
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Header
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
YOLO_WEIGHTS = "/some-path/segmentation.pt"

# OOD / classifier config
OOD_THRESHOLD = 7.5
OOD_CLASS_MEANS = Path("/some-path/class_means.npy")
OOD_PRECISION = Path("/some-path/precision.npy")
OOD_EMBED_DIM = 128

OOD_WEIGHTS = Path("/some-path/resnet_best.pth")  # ResNet18
OOD_WEIGHTS_QUANT = Path("/some-path/resnet_quantized.pth")

CLS_WEIGHTS = Path("/some-path/mobile_best.pth")  # MobileNetV3
CLS_WEIGHTS_QUANT = Path("/some-path/mobile_quantized.pth")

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

        self.rgb_subscription = self.create_subscription(Image, "rgb", self.rgb_callback, 10)
        self.dep_subscription = self.create_subscription(Image, "depth", self.dep_callback, 10)
        self.publisher = self.create_publisher(DetectionMessageList, "ai_output", 10)
        self.im_publisher = self.create_publisher(Image, "ai_rgb_output", 10)

        self.rgb_image = None
        self.dep_image = None
        self.is_running = False

        self.bridge = CvBridge()
        self.get_logger().info("AI Publisher Node has been started.")

        self.yolo = YOLO(YOLO_WEIGHTS)

        self.transform = build_transform()
        if USE_OOD:
            ood_path = OOD_WEIGHTS_QUANT if USE_QUANTIZED else OOD_WEIGHTS
            ood_state = torch.load(ood_path, map_location="cpu")
            
            self.ood_model = FastOODNet(num_classes=len(OOD_CLASS_NAMES), embed_dim=OOD_EMBED_DIM)
            if USE_QUANTIZED:
                import torch.quantization as tq
                self.ood_model = tq.quantize_dynamic(self.ood_model, {torch.nn.Linear}, dtype=torch.qint8)   
                
            self.ood_model.load_state_dict(ood_state, strict=True)
            self.ood_model.to(DEVICE).eval()
            self.class_names = OOD_CLASS_NAMES
            self.class_means = np.load(OOD_CLASS_MEANS, allow_pickle=True).item()
            self.precision = np.load(OOD_PRECISION)
            self.threshold = float(OOD_THRESHOLD)
        else:
            cls_state = torch.load(CLS_WEIGHTS, map_location="cpu")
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
 
    def rgb_callback(self, msg):
        if self.is_running:
            return
        self.rgb_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        self.try_run_ai()

    def dep_callback(self, msg):
        if self.is_running:
            return
        dep = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        if dep.ndim == 3:
            dep = cv2.cvtColor(dep, cv2.COLOR_BGR2GRAY)
        if dep.dtype != np.uint8:
            dep = dep.astype(np.uint8)
        self.dep_image = dep
        self.try_run_ai()

    def try_run_ai(self):
        if self.rgb_image is None or self.dep_image is None:
            return
        self.is_running = True
        results, outimg = self.run_ai2(self.rgb_image, self.dep_image)
        current_time = self.get_clock().now()
        header = Header()
        header.stamp = current_time.to_msg()
        header.frame_id = "ai_link"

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
                ros_image_rgb = self.bridge.cv2_to_imgmsg(self.rgb_image, encoding="bgr8")
            ros_image_rgb.header = header
            self.im_publisher.publish(ros_image_rgb)
        self.rgb_image = None
        self.dep_image = None
        self.is_running = False

    def run_ai2(self, rgb_image, dep_image):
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
        dep_for_depth = dep_up  # match RGB resolution for depth sampling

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
            if depth_values.size > 0:
                avg_depth = round(float(np.percentile(depth_values, 40)) * 0.25, 1)
            else:
                avg_depth = 1000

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
