#!/usr/bin/env python3
"""Explain one fundus photograph with the trained grading model.

Usage:
    python explain.py path/to/fundus.jpg
    python explain.py path/to/fundus.jpg --out overlay.png

Outputs the predicted diabetic-retinopathy grade (0-4) with class
probabilities, a Grad-CAM overlay image showing which regions most
influenced the prediction, and a structured plain-language explanation.

This is a research/education tool. It is NOT a diagnosis, not a medical
device, and not a substitute for examination by an ophthalmologist or
trained grader. Anyone with diabetes needs regular retinal screening
through their clinical care pathway regardless of what this tool says.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from PIL import Image

from src.data import GRADE_NAMES
from src.model import GradCAM, build_backbone

ROOT = os.path.dirname(os.path.abspath(__file__))
HEAD_PATH = os.path.join(ROOT, "models", "head.npz")

GRADE_MEANING = {
    0: "No diabetic retinopathy signs were recognised in this image.",
    1: "Mild non-proliferative diabetic retinopathy: early changes such as "
       "microaneurysms (tiny bulges in small retinal vessels).",
    2: "Moderate non-proliferative diabetic retinopathy: more extensive "
       "vessel changes and retinal haemorrhages than mild disease. "
       "Grade 2 and above is the usual 'referable' range in screening.",
    3: "Severe non-proliferative diabetic retinopathy: extensive retinal "
       "damage with a high risk of progressing to proliferative disease.",
    4: "Proliferative diabetic retinopathy: new, fragile vessels have grown "
       "on the retina, with risk of bleeding and vision loss. This grade "
       "needs urgent specialist assessment in real clinical care.",
}


def focus_description(cam: np.ndarray) -> str:
    """Describe where the Grad-CAM mass sits, without over-claiming.

    The model does not detect or name lesions. This only reports the
    location of the highlight (peak quadrant, central vs peripheral,
    spread), so a human reviewer can compare it with the vessels, optic
    disc, macula and any visible lesions in the photograph.
    """
    h, w = cam.shape
    peak_y, peak_x = np.unravel_index(np.argmax(cam), cam.shape)
    vertical = "upper" if peak_y < h / 2 else "lower"
    horizontal = "left" if peak_x < w / 2 else "right"
    dist = np.hypot(peak_x - w / 2, peak_y - h / 2) / (w / 2)  # 0 centre, ~1 edge
    zone = "central" if dist < 0.35 else ("mid-peripheral" if dist < 0.7 else "peripheral")
    total = cam.sum()
    if total > 0:
        yy, xx = np.mgrid[0:h, 0:w]
        cy = float((cam * yy).sum() / total) / h
        cx = float((cam * xx).sum() / total) / w
        spread = float(np.sqrt((cam * ((xx / w - cx) ** 2 + (yy / h - cy) ** 2)).sum() / total))
    else:
        spread = 0.0
    spread_word = "tightly concentrated" if spread < 0.18 else (
        "moderately spread" if spread < 0.30 else "widely spread")
    return (
        f"The highlight peaks in the {vertical}-{horizontal} part of the image "
        f"({zone} retina in image coordinates) and is {spread_word}. "
        "Regions like this may contain blood vessels, the optic disc, the "
        "macula or lesions such as haemorrhages and exudates — but the model "
        "does not identify which of these it responded to, and highlights "
        "can fall on image artefacts or normal anatomy. Treat the overlay "
        "as a prompt for human review, not as a lesion map."
    )


def quality_warnings(image: Image.Image) -> list[str]:
    """Cheap sanity checks so obviously unsuitable inputs are flagged."""
    warnings = []
    arr = np.asarray(image.convert("RGB")).astype(float)
    brightness = arr.mean()
    if brightness < 25:
        warnings.append("The image is very dark; grading may be unreliable.")
    if brightness > 230:
        warnings.append("The image is very bright/washed out; grading may be unreliable.")
    if min(image.size) < 224:
        warnings.append(
            f"The image is small ({image.size[0]}x{image.size[1]}); fine lesions "
            "may not be visible at this resolution.")
    # Fundus photos have a circular field on black; a photo with almost no
    # dark surround may not be a fundus photograph at all.
    dark_fraction = float((arr.max(axis=2) < 12).mean())
    if dark_fraction < 0.02:
        warnings.append(
            "No dark surround was detected, so this may not be a standard "
            "fundus photograph; the model was trained only on fundus photos "
            "and its output on other images is meaningless.")
    return warnings


def save_overlay(display: Image.Image, cam: np.ndarray, path: str):
    """Blend the CAM heatmap over the fundus image and save as PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
    axes[0].imshow(display)
    axes[0].set_title("Fundus photograph (cropped)", fontsize=9)
    axes[0].axis("off")
    axes[1].imshow(display)
    axes[1].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    axes[1].set_title("Grad-CAM highlight (not a lesion map)", fontsize=9)
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def explain(image_path: str, out_path: str) -> dict:
    if not os.path.exists(HEAD_PATH):
        raise SystemExit(
            f"No trained head found at {HEAD_PATH}. Run `python train.py` first "
            "(model weights are gitignored and are not distributed with the code)."
        )
    head = np.load(HEAD_PATH)
    image = Image.open(image_path).convert("RGB")
    warnings = quality_warnings(image)

    net = build_backbone()
    cam = GradCAM(net, head["weight"], head["bias"])
    probs, cam_map, grade, display = cam(image)
    save_overlay(display, cam_map, out_path)

    confidence = float(probs[grade])
    runner_up = int(np.argsort(probs)[-2])
    referable_prob = float(probs[2:].sum())

    print("=" * 68)
    print("Diabetic retinopathy grading — research model, NOT a diagnosis")
    print("=" * 68)
    print(f"Image: {image_path}")
    print(f"Predicted grade: {grade} — {GRADE_NAMES[grade]}")
    print(f"Confidence (model probability for this grade): {confidence:.1%}")
    print(f"Runner-up grade: {runner_up} — {GRADE_NAMES[runner_up]} "
          f"({probs[runner_up]:.1%})")
    print("All grade probabilities: " +
          ", ".join(f"{g}: {probs[g]:.1%}" for g in range(5)))
    print(f"Combined probability of referable grades (2-4): {referable_prob:.1%}")
    print()
    print("What this grade means:")
    print(" ", GRADE_MEANING[grade])
    print()
    print("How much to trust the confidence number:")
    print("  It is the model's own probability, not a measured accuracy. "
          "This model was trained on 413 images from one Indian dataset "
          "(IDRiD) and its probabilities are not calibrated; treat a high "
          "number as 'the model is sure', not 'the model is right'. "
          "Neighbouring grades (e.g. mild vs moderate) are genuinely hard "
          "to separate, even for human graders.")
    print()
    print("Where the model looked (Grad-CAM):")
    print(" ", focus_description(cam_map))
    print(f"  Overlay saved to: {out_path}")
    if warnings:
        print()
        print("Image-quality warnings:")
        for wtext in warnings:
            print("  -", wtext)
    print()
    print("Limitations:")
    print("  - Trained on a single dataset from one site in India; cameras, "
          "image quality and populations elsewhere may shift performance.")
    print("  - Mild disease (grade 1) was rare in training, so early "
          "disease is the easiest for this model to miss.")
    print("  - The model grades one photograph; it does not examine the "
          "other eye, measure vision, or know the person's diabetes history.")
    print()
    print("Not a diagnosis: this output must not be used to decide anyone's "
          "care. Diabetic eye disease needs assessment by an ophthalmologist "
          "or trained retinal grader through a proper screening pathway. "
          "If this image came from a real patient, refer it through that "
          "pathway regardless of the grade shown here.")
    return {
        "predicted_grade": int(grade),
        "grade_name": GRADE_NAMES[grade],
        "confidence": confidence,
        "probabilities": {f"grade_{g}": float(probs[g]) for g in range(5)},
        "referable_probability_grade_ge_2": referable_prob,
        "overlay_path": out_path,
        "warnings": warnings,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", help="path to a colour fundus photograph")
    ap.add_argument("--out", default="gradcam_overlay.png",
                    help="where to save the Grad-CAM overlay PNG")
    args = ap.parse_args()
    explain(args.image, args.out)
