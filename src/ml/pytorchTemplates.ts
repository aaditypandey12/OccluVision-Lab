export interface PyTorchFileSpec {
  filename: string;
  title: string;
  description: string;
  code: string;
}

export const PYTORCH_FILES: PyTorchFileSpec[] = [
  {
    filename: 'model.py',
    title: 'Dual-Head Multi-Task CNN Architecture',
    description: 'Shared convolutional backbone with parallel classification and binary occlusion detection heads.',
    code: `import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Standard Conv-BatchNorm-ReLU-Pool perception block."""

    def __init__(self, in_channels: int, out_channels: int, pool: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class RoadSignOcclusionCNN(nn.Module):
    """Multi-task CNN for GTSRB sign classification and binary occlusion detection.

    Input shape: (B, 3, 48, 48)
    Outputs:
        sign_logits: (B, num_classes) unnormalized scores for traffic sign class
        occlusion_logit: (B, 1) unnormalized score for binary occlusion presence
    """

    def __init__(self, num_classes: int = 43, dropout: float = 0.25) -> None:
        super().__init__()
        # Shared feature extractor (48x48 -> 24x24 -> 12x12 -> 6x6)
        self.backbone = nn.Sequential(
            ConvBlock(3, 32, pool=True),
            ConvBlock(32, 64, pool=True),
            ConvBlock(64, 128, pool=True),
            ConvBlock(128, 128, pool=False),
        )

        # Head 1: Traffic sign classification branch
        self.class_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
            nn.Linear(128 * 9, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

        # Head 2: Binary occlusion detection branch
        self.occlusion_head = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(64 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.8),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        sign_logits = self.class_head(features)
        occlusion_logit = self.occlusion_head(features)
        return sign_logits, occlusion_logit
`,
  },
  {
    filename: 'occluders.py',
    title: 'Synthetic Occlusion Augmentation Engine',
    description: 'Procedural leaves, mud splatters, graffiti strokes, and snow overlays with exact sign coverage computation.',
    code: `import random
from typing import Literal, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OccluderKind = Literal["leaves", "mud", "graffiti", "snow"]


class SyntheticSignOccluder:
    """Applies realistic road-sign occluders and returns binary occlusion ground truth."""

    def __init__(
        self,
        occlusion_prob: float = 0.5,
        min_coverage_threshold: float = 0.12,
        occluder_types: Tuple[OccluderKind, ...] = ("leaves", "mud", "graffiti", "snow"),
    ) -> None:
        self.occlusion_prob = occlusion_prob
        self.min_coverage_threshold = min_coverage_threshold
        self.occluder_types = occluder_types

    def __call__(self, image: Image.Image) -> tuple[Image.Image, float, float]:
        """Returns (augmented_image, binary_label, coverage_ratio)."""
        if random.random() > self.occlusion_prob:
            return image, 0.0, 0.0

        w, h = image.size
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        mask = Image.new("L", (w, h), 0)
        kind = random.choice(self.occluder_types)

        if kind == "leaves":
            self._draw_leaves(overlay, mask, w, h)
        elif kind == "mud":
            self._draw_mud(overlay, mask, w, h)
        elif kind == "graffiti":
            self._draw_graffiti(overlay, mask, w, h)
        else:
            self._draw_snow(overlay, mask, w, h)

        composed = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")

        # Measure coverage inside central sign ROI (inner 72% circular region)
        yy, xx = np.ogrid[:h, :w]
        roi = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) <= (min(w, h) * 0.36) ** 2
        mask_arr = (np.array(mask) > 127) & roi
        coverage = float(mask_arr.sum()) / max(1, int(roi.sum()))
        label = 1.0 if coverage >= self.min_coverage_threshold else 0.0
        return composed, label, coverage

    def _draw_leaves(self, overlay: Image.Image, mask: Image.Image, w: int, h: int) -> None:
        draw_img = ImageDraw.Draw(overlay)
        draw_msk = ImageDraw.Draw(mask)
        for _ in range(random.randint(3, 6)):
            cx = random.uniform(w * 0.15, w * 0.85)
            cy = random.uniform(h * 0.15, h * 0.85)
            rx = random.uniform(w * 0.12, w * 0.25)
            ry = rx * random.uniform(0.35, 0.55)
            color = random.choice([(46, 94, 42, 235), (72, 118, 52, 235), (122, 82, 34, 235)])
            bbox = [cx - rx, cy - ry, cx + rx, cy + ry]
            draw_img.ellipse(bbox, fill=color)
            draw_msk.ellipse(bbox, fill=255)

    def _draw_mud(self, overlay: Image.Image, mask: Image.Image, w: int, h: int) -> None:
        draw_img = ImageDraw.Draw(overlay)
        draw_msk = ImageDraw.Draw(mask)
        for _ in range(random.randint(3, 7)):
            cx = random.uniform(w * 0.18, w * 0.82)
            cy = random.uniform(h * 0.18, h * 0.82)
            r = random.uniform(w * 0.07, w * 0.17)
            pts = [
                (
                    cx + np.cos(a) * r * random.uniform(0.55, 1.25),
                    cy + np.sin(a) * r * random.uniform(0.55, 1.25),
                )
                for a in np.linspace(0, 2 * np.pi, 9, endpoint=False)
            ]
            color = random.choice([(74, 50, 31, 240), (92, 63, 40, 240), (59, 38, 22, 240)])
            draw_img.polygon(pts, fill=color)
            draw_msk.polygon(pts, fill=255)

    def _draw_graffiti(self, overlay: Image.Image, mask: Image.Image, w: int, h: int) -> None:
        draw_img = ImageDraw.Draw(overlay)
        draw_msk = ImageDraw.Draw(mask)
        color = random.choice([(24, 24, 38, 235), (147, 51, 234, 230), (219, 39, 119, 230)])
        width = max(2, int(w * random.uniform(0.06, 0.11)))
        for _ in range(random.randint(2, 4)):
            pts = [(random.uniform(w * 0.12, w * 0.88), random.uniform(h * 0.12, h * 0.88)) for _ in range(4)]
            draw_img.line(pts, fill=color, width=width, joint="curve")
            draw_msk.line(pts, fill=255, width=width, joint="curve")

    def _draw_snow(self, overlay: Image.Image, mask: Image.Image, w: int, h: int) -> None:
        patch = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw_p = ImageDraw.Draw(patch)
        draw_msk = ImageDraw.Draw(mask)
        for _ in range(random.randint(3, 6)):
            cx = random.uniform(w * 0.15, w * 0.85)
            cy = random.uniform(h * 0.12, h * 0.72)
            r = random.uniform(w * 0.10, w * 0.21)
            draw_p.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(242, 246, 250, 235))
            draw_msk.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
        patch = patch.filter(ImageFilter.GaussianBlur(radius=max(1.0, w * 0.015)))
        overlay.alpha_composite(patch)
`,
  },
  {
    filename: 'dataset.py',
    title: 'GTSRB Multi-Task Dataset Wrapper',
    description: 'PyTorch Dataset integrating torchvision GTSRB with dynamic synthetic occlusion generation.',
    code: `from typing import Callable, Optional
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from occluders import SyntheticSignOccluder


class OccludedGTSRBDataset(Dataset):
    """Wraps torchvision.datasets.GTSRB for multi-task sign + occlusion learning."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        img_size: int = 48,
        occlusion_prob: float = 0.5,
        min_coverage_threshold: float = 0.12,
        download: bool = True,
        base_transform: Optional[Callable] = None,
    ) -> None:
        self.base_ds = datasets.GTSRB(root=root, split=split, download=download)
        self.occluder = SyntheticSignOccluder(
            occlusion_prob=occlusion_prob,
            min_coverage_threshold=min_coverage_threshold,
        )
        self.tensor_transform = base_transform or transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.340, 0.312, 0.321], std=[0.272, 0.260, 0.266]),
        ])

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img, sign_label = self.base_ds[idx]
        occ_img, occ_label, _coverage = self.occluder(img)
        tensor_img = self.tensor_transform(occ_img)
        return (
            tensor_img,
            torch.tensor(sign_label, dtype=torch.long),
            torch.tensor(occ_label, dtype=torch.float32),
        )
`,
  },
  {
    filename: 'train_eval.py',
    title: 'Multi-Task Training & Safety Evaluation Loop',
    description: 'Trains the dual-head network and evaluates Precision, Recall, F1, and False Negative Rate for occlusion safety.',
    code: `import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score

from dataset import OccludedGTSRBDataset
from model import RoadSignOcclusionCNN


def evaluate_safety_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    occ_threshold: float = 0.35,  # Safety-tuned threshold favoring high recall
) -> dict[str, float]:
    model.eval()
    cls_correct, total = 0, 0
    y_occ_true, y_occ_scores = [], []

    with torch.no_grad():
        for images, sign_labels, occ_labels in loader:
            images = images.to(device)
            sign_logits, occ_logit = model(images)

            preds = sign_logits.argmax(dim=1).cpu()
            cls_correct += int((preds == sign_labels).sum())
            total += sign_labels.size(0)

            probs = torch.sigmoid(occ_logit).squeeze(1).cpu().numpy()
            y_occ_true.extend(occ_labels.numpy().tolist())
            y_occ_scores.extend(probs.tolist())

    y_true_arr = np.array(y_occ_true, dtype=np.int32)
    y_score_arr = np.array(y_occ_scores, dtype=np.float32)
    y_pred_arr = (y_score_arr >= occ_threshold).astype(np.int32)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="binary", zero_division=0
    )
    fn = int(((y_true_arr == 1) & (y_pred_arr == 0)).sum())
    tp = int(((y_true_arr == 1) & (y_pred_arr == 1)).sum())
    fnr = fn / max(1, fn + tp)

    return {
        "sign_accuracy": cls_correct / max(1, total),
        "occ_precision": float(precision),
        "occ_recall": float(recall),
        "occ_f1": float(f1),
        "occ_fnr": float(fnr),
        "pr_auc": float(average_precision_score(y_true_arr, y_score_arr)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_score_arr)),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = OccludedGTSRBDataset("./data", split="train", occlusion_prob=0.55)
    test_ds = OccludedGTSRBDataset("./data", split="test", occlusion_prob=0.50)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=4)

    model = RoadSignOcclusionCNN(num_classes=43).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    cls_criterion = nn.CrossEntropyLoss()
    occ_criterion = nn.BCEWithLogitsLoss()
    occ_loss_weight = 1.25

    for epoch in range(1, 16):
        model.train()
        running_loss = 0.0
        for images, sign_labels, occ_labels in train_loader:
            images = images.to(device)
            sign_labels = sign_labels.to(device)
            occ_labels = occ_labels.to(device).unsqueeze(1)

            optimizer.zero_grad()
            sign_logits, occ_logit = model(images)
            loss_cls = cls_criterion(sign_logits, sign_labels)
            loss_occ = occ_criterion(occ_logit, occ_labels)
            loss = loss_cls + occ_loss_weight * loss_occ
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())

        metrics = evaluate_safety_metrics(model, test_loader, device, occ_threshold=0.35)
        print(
            f"Epoch {epoch:02d} | Loss: {running_loss / len(train_loader):.4f} | "
            f"Sign Acc: {metrics['sign_accuracy']:.3f} | "
            f"Occ P: {metrics['occ_precision']:.3f} R: {metrics['occ_recall']:.3f} "
            f"F1: {metrics['occ_f1']:.3f} | PR-AUC: {metrics['pr_auc']:.3f}"
        )


if __name__ == "__main__":
    main()
`,
  },
];
