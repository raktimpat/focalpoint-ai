"""DeepLabv3-ResNet101 foreground segmentation (PyTorch / TorchVision)."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision.models.segmentation import DeepLabV3_ResNet101_Weights, deeplabv3_resnet101

BACKGROUND_CLASS = 0  # VOC label map: class 0 is background


class Segmenter:
    """Wraps a pretrained DeepLabv3-ResNet101 and returns a soft foreground probability map."""

    def __init__(self, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        weights = DeepLabV3_ResNet101_Weights.DEFAULT
        self.model = deeplabv3_resnet101(weights=weights).eval().to(self.device)
        self.preprocess = weights.transforms()

    @torch.inference_mode()
    def foreground_mask(self, image: Image.Image, target_class: int | None = None) -> np.ndarray:
        """Return an (H, W) float32 map in [0, 1] at the input image's resolution.

        By default foreground = 1 - P(background). Pass a VOC class index to isolate one class.
        """
        x = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        probs = self.model(x)["out"][0].softmax(dim=0)
        fg = 1.0 - probs[BACKGROUND_CLASS] if target_class is None else probs[target_class]
        fg = torch.nn.functional.interpolate(
            fg[None, None], size=(image.height, image.width), mode="bilinear", align_corners=False
        )
        return fg[0, 0].cpu().numpy()
