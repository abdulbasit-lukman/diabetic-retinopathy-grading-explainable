"""MobileNetV2 transfer-learning model, fundus preprocessing and Grad-CAM.

The ImageNet-pretrained MobileNetV2 backbone is frozen and used as a
feature extractor (1280-d pooled features); a classifier head is trained
on top. MobileNetV2 (~3.5M parameters) keeps the whole pipeline
trainable on CPU, which matters for reproducibility in low-resource
settings. Grad-CAM is computed on the final convolutional block against
the trained head, so saliency reflects the exact classifier evaluated.

Preprocessing is deliberately light: crop the black surround (fundus
photos are a circular field on a black background, and the amount of
black varies by camera), then resize to 224x224. I do not apply
colour-normalisation tricks (e.g. Ben Graham local-mean subtraction) in
the headline model: with 413 training images I prefer one simple,
inspectable pipeline over a stack of preprocessing choices I cannot
validate properly at this sample size. The trade-off is stated in the
README.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224


def crop_black_border(image: Image.Image, threshold: int = 12) -> Image.Image:
    """Crop to the bounding box of pixels brighter than ``threshold``.

    Falls back to the original image if the mask is empty or degenerate
    (e.g. a very dark or non-fundus image), so explain.py never crashes
    on odd inputs — it just grades what it was given, with warnings.
    """
    img = image.convert("RGB")
    grey = np.asarray(img).max(axis=2)
    mask = grey > threshold
    if mask.sum() < 100:
        return img
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(cols[0]), int(cols[-1]) + 1
    if bottom - top < 32 or right - left < 32:
        return img
    return img.crop((left, top, right, bottom))


def preprocess(image: Image.Image) -> Image.Image:
    """Cropped fundus field at model input size (for display and Grad-CAM)."""
    return crop_black_border(image).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)


def build_backbone() -> nn.Module:
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
    net = models.mobilenet_v2(weights=weights)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def eval_transform():
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


@torch.no_grad()
def extract_features(net, images, batch_size=16, flip=False):
    """Pooled 1280-d features for an iterable of PIL images.

    Images are consumed as a stream (one batch at a time) because the
    source photographs are 4288x2848: decoding a whole split into a list
    first would exhaust memory on a small machine. Callers pass a
    generator that decodes one record at a time.

    ``flip=True`` extracts features of horizontally flipped copies, which
    is how flip augmentation is applied without storing augmented images.
    A flipped fundus photo is anatomically plausible (it resembles the
    fellow eye), so this augmentation does not create impossible images.
    """
    tf = eval_transform()
    feats, batch = [], []

    def flush():
        if not batch:
            return
        x = torch.stack(batch)
        f = net.features(x)
        f = nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
        feats.append(f.numpy())
        batch.clear()

    for img in images:
        im = preprocess(img)
        if flip:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        batch.append(tf(im))
        if len(batch) == batch_size:
            flush()
    flush()
    return np.concatenate(feats)


class GradCAM:
    """Grad-CAM on MobileNetV2's last conv block for a linear multiclass head."""

    def __init__(self, net, head_weight: np.ndarray, head_bias: np.ndarray):
        """head_weight: (n_classes, 1280), head_bias: (n_classes,)."""
        self.net = net
        self.target_layer = net.features[-1]
        self.head = nn.Linear(head_weight.shape[1], head_weight.shape[0])
        with torch.no_grad():
            self.head.weight.copy_(torch.tensor(head_weight, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(head_bias, dtype=torch.float32))
        self.activations = None
        self.gradients = None
        self.target_layer.register_forward_hook(self._fwd)
        self.target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, module, inputs, output):
        self.activations = output

    def _bwd(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, image: Image.Image, class_idx: int | None = None):
        """Return (class probabilities, CAM at 224x224, class used, display image).

        The CAM is for ``class_idx`` (default: the predicted class) and is
        aligned with the preprocessed (cropped, resized) display image.
        """
        display = preprocess(image)
        x = eval_transform()(display).unsqueeze(0)
        # Need gradients w.r.t. activations even though the backbone is frozen.
        for p in self.net.parameters():
            p.requires_grad_(True)
        self.net.zero_grad()
        feats = self.net.features(x)
        pooled = nn.functional.adaptive_avg_pool2d(feats, 1).flatten(1)
        logits = self.head(pooled)
        probs = torch.softmax(logits, dim=1)[0].detach().numpy()
        if class_idx is None:
            class_idx = int(np.argmax(probs))
        logits[0, class_idx].backward()
        for p in self.net.parameters():
            p.requires_grad_(False)

        acts = self.activations[0].detach()   # C x h x w
        grads = self.gradients[0].detach()    # C x h x w
        weights = grads.mean(dim=(1, 2))      # C
        cam = torch.relu((weights[:, None, None] * acts).sum(0)).numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(
            display.size, Image.BILINEAR
        )
        return probs, np.asarray(cam_img) / 255.0, class_idx, display
