"""ROS-independent loading and execution of the perception models."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.transforms import functional as TF
from ultralytics import YOLO


LABEL_TO_ID = {
    "red": 0,
    "green": 1,
    "north": 2,
    "south": 3,
    "east": 4,
    "west": 5,
    "obstacle": 6,
}
OOD_CLASS_NAMES = ["east", "green", "north", "red", "south", "west"]
CLS_CLASS_NAMES = ["east", "green", "north", "obstacle", "red", "south", "west"]


class PadToSquare:
    def __init__(self, fill=0):
        self.fill = fill

    def __call__(self, image):
        width, height = image.size
        size = max(width, height)
        horizontal = size - width
        vertical = size - height
        return TF.pad(
            image,
            (
                horizontal // 2,
                vertical // 2,
                horizontal - horizontal // 2,
                vertical - vertical // 2,
            ),
            fill=self.fill,
        )


class FastOODNet(torch.nn.Module):
    def __init__(self, num_classes=2, embed_dim=128):
        super().__init__()
        backbone = models.resnet18(weights=None)
        self.backbone = torch.nn.Sequential(*list(backbone.children())[:-1])
        self.proj = torch.nn.Linear(512, embed_dim)
        self.classifier = torch.nn.Linear(embed_dim, num_classes)

    def forward(self, inputs, return_features=False):
        features = self.backbone(inputs).flatten(1)
        embeddings = self.proj(features)
        logits = self.classifier(embeddings)
        return (logits, embeddings) if return_features else logits


class MobileNetClassifier(torch.nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        backbone = models.mobilenet_v3_small(weights=None)
        self.features = backbone.features
        self.pool = backbone.avgpool
        self.classifier = torch.nn.Linear(
            backbone.classifier[0].in_features, num_classes
        )

    def forward(self, inputs):
        return self.classifier(self.pool(self.features(inputs)).flatten(1))


def select_device(requested="auto"):
    requested = requested.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested not in {"cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cpu, cuda, or mps")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    return requested


def _load_state(path):
    state = torch.load(path, map_location="cpu")
    return state.get("model_state", state) if isinstance(state, dict) else state


class PerceptionModels:
    """Own the YOLO segmenter and one RGB classifier."""

    def __init__(
        self,
        model_dir,
        *,
        use_ood=True,
        use_quantized=False,
        ood_threshold=7.5,
        minimum_confidence=0.9,
        embed_dim=128,
        device="auto",
    ):
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.use_ood = bool(use_ood)
        self.use_quantized = bool(use_quantized)
        self.minimum_confidence = float(minimum_confidence)
        self.device = select_device(device)
        if self.use_quantized and self.device != "cpu":
            raise ValueError("dynamic quantized classifiers require device=cpu")

        self.yolo = YOLO(str(self._required("segmentation.pt")))
        image_size = 224 if self.use_ood else 160
        self.transform = transforms.Compose(
            [
                PadToSquare(),
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        if self.use_ood:
            filename = "resnet_quantized.pth" if self.use_quantized else "resnet_best.pth"
            self.classifier = FastOODNet(len(OOD_CLASS_NAMES), embed_dim)
            self.class_names = OOD_CLASS_NAMES
            self.class_means = np.load(
                self._required("class_means.npy"), allow_pickle=True
            ).item()
            self.precision = np.load(self._required("precision.npy"))
            threshold_file = self.model_dir / "ood_threshold.npy"
            self.ood_threshold = (
                float(np.asarray(np.load(threshold_file)).reshape(-1)[0])
                if threshold_file.exists()
                else float(ood_threshold)
            )
        else:
            filename = "mobile_quantized.pth" if self.use_quantized else "mobile_best.pth"
            self.classifier = MobileNetClassifier(len(CLS_CLASS_NAMES))
            self.class_names = CLS_CLASS_NAMES
            self.class_means = None
            self.precision = None
            self.ood_threshold = None

        if self.use_quantized:
            self.classifier = torch.quantization.quantize_dynamic(
                self.classifier, {torch.nn.Linear}, dtype=torch.qint8
            )
        self.classifier.load_state_dict(_load_state(self._required(filename)), strict=True)
        self.classifier.to(self.device).eval()

    def _required(self, filename):
        path = self.model_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"required model artifact not found: {path}")
        return path

    def segment(self, depth_bgr):
        return self.yolo.predict(depth_bgr, verbose=False, device=self.device)[0]

    def classify(self, pil_crops):
        if not pil_crops:
            return []
        inputs = torch.stack([self.transform(crop) for crop in pil_crops]).to(self.device)
        with torch.no_grad():
            if self.use_ood:
                logits, features = self.classifier(inputs, return_features=True)
                distances = self._mahalanobis(features.cpu().numpy())
            else:
                logits = self.classifier(inputs)
                distances = None
            probabilities = F.softmax(logits, dim=1)
            confidences, indices = probabilities.max(dim=1)

        output = []
        for position, (confidence_tensor, index_tensor) in enumerate(
            zip(confidences, indices)
        ):
            confidence = float(confidence_tensor.item())
            label = self.class_names[int(index_tensor.item())]
            rejected = confidence < self.minimum_confidence
            if distances is not None:
                rejected = rejected or distances[position].min() > self.ood_threshold
            if rejected:
                label = "obstacle"
            output.append((LABEL_TO_ID[label], label, confidence))
        return output

    def _mahalanobis(self, features):
        distances = []
        for mean in self.class_means.values():
            difference = features - mean
            distances.append(
                np.sqrt(np.sum(difference * difference * self.precision, axis=1))
            )
        return np.stack(distances, axis=1)
