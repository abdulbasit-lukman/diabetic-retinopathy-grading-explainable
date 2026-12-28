#!/usr/bin/env python3
"""Train/evaluate diabetic-retinopathy grading on IDRiD disease grading.

Usage:
    python train.py                 # full run (uses cached features if present)
    python train.py --smoke         # tiny subset, verifies the pipeline end-to-end
    python train.py --no-cache      # recompute MobileNetV2 features

Protocol: the official IDRiD test split (103 images) is held out and
evaluated once, for the final model only. Model selection (logistic
regression regularisation strength, and comparison against ordinal-aware
heads) uses stratified 5-fold cross-validation inside the official train
split (413 images), with flipped copies kept in the same fold as their
original image. The final head is then retrained on all 413 training
images. No patient/eye IDs are available — see src/data.py.

Outputs: results/metrics.json, figures/*.svg, models/head.npz (gitignored).
Raw data is NOT redistributed; download instructions are in README.md.
This is a research/education model, not a diagnostic device.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.data import GRADE_NAMES, decode_image, load_split, summarise
from src.evaluate import (
    compute_metrics,
    fig_confusion_matrix,
    fig_examples_per_grade,
    fig_grade_distribution,
    fig_gradcam,
)
from src.model import GradCAM, build_backbone, extract_features, preprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
TRAIN_PARQUET = os.path.join(ROOT, "data", "idrid_train.parquet")
TEST_PARQUET = os.path.join(ROOT, "data", "idrid_test.parquet")
CACHE = os.path.join(ROOT, "data", "features_cache.npz")
HEAD_PATH = os.path.join(ROOT, "models", "head.npz")
C_GRID = [0.003, 0.01, 0.03, 0.1]
# sklearn>=1.10 deprecates LogisticRegression(C=...) in favour of alpha=1/C;
# C is kept for compatibility with older sklearn in requirements.txt.
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.*")


def get_features(net, splits, use_cache=True):
    """Features per split (+ flipped training copies), cached to disk.

    The cache is keyed by the ordered image IDs of every split, so a
    changed split or dataset invalidates it instead of silently reusing
    features for the wrong images.
    """
    ids = {name: [r["image_id"] for r in recs] for name, recs in splits.items()}
    if use_cache and os.path.exists(CACHE):
        z = np.load(CACHE)
        if all(f"ids_{name}" in z and list(z[f"ids_{name}"]) == ids[name]
               for name in splits):
            print("Using cached features:", CACHE)
            return {name: z[f"feats_{name}"] for name in splits}, z["feats_train_flip"]
    feats = {}
    for name, recs in splits.items():
        t0 = time.time()
        feats[name] = extract_features(net, (decode_image(r) for r in recs))
        print(f"Extracted {name} features for {len(recs)} images in {time.time()-t0:.0f}s")
    t0 = time.time()
    feats_flip = extract_features(
        net, (decode_image(r) for r in splits["train"]), flip=True
    )
    print(f"Extracted flipped training features in {time.time()-t0:.0f}s")
    if use_cache:  # smoke runs must not overwrite the full-run cache
        np.savez_compressed(
            CACHE,
            feats_train_flip=feats_flip,
            **{f"feats_{name}": feats[name] for name in splits},
            **{f"ids_{name}": np.array(ids[name]) for name in splits},
        )
    return feats, feats_flip


def fit_lr(X, y, C):
    """Balanced multinomial logistic regression on standardised features.

    class_weight="balanced" because grade 1 (mild) has only 20 training
    images against 136 for grade 2; without it the head can buy accuracy
    by almost never predicting mild disease. The cost — more false
    alarms on common grades — is visible in the confusion matrix.
    Regularisation matters at 1280 features / ~800 augmented samples,
    which is why C is chosen by cross-validation rather than defaulted.
    """
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=1000, tol=1e-3, class_weight="balanced")
    clf.fit(scaler.transform(X), y)
    return scaler, clf


def _cv_scores(predict_fold, X, X_flip, y, folds):
    """Mean/std QWK and accuracy over folds; flips stay with their original."""
    qwks, accs = [], []
    for tr_idx, va_idx in folds:
        X_tr = np.concatenate([X[tr_idx], X_flip[tr_idx]])
        y_tr = np.concatenate([y[tr_idx], y[tr_idx]])
        pred = predict_fold(X_tr, y_tr, X[va_idx])
        qwks.append(cohen_kappa_score(y[va_idx], pred, weights="quadratic"))
        accs.append(accuracy_score(y[va_idx], pred))
    return {
        "cv_quadratic_weighted_kappa_mean": float(np.mean(qwks)),
        "cv_quadratic_weighted_kappa_std": float(np.std(qwks)),
        "cv_accuracy_mean": float(np.mean(accs)),
        "fold_qwks": [float(q) for q in qwks],
    }


def cross_validate_heads(X, X_flip, y):
    """Compare head variants by CV inside the official train split only.

    1. Headline family: balanced multinomial logistic regression, C grid.
    2. Regression-to-grade: Ridge predicting the numeric grade, rounded
       and clipped. Respects ordering directly but gives no class
       probabilities for explain.py.
    3. Cumulative-link style: four binary logistic regressions for
       P(grade > k), combined into grade probabilities. Also respects
       ordering; four separately fitted models whose outputs must be
       monotonised.
    """
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
    results = {}

    for C in C_GRID:
        def predict_lr(X_tr, y_tr, X_va, C=C):
            scaler, clf = fit_lr(X_tr, y_tr, C)
            return clf.predict(scaler.transform(X_va))
        results[f"logistic_regression_C_{C}"] = _cv_scores(
            predict_lr, X, X_flip, y, folds)
        print(f"CV logistic C={C}: "
              f"QWK {results[f'logistic_regression_C_{C}']['cv_quadratic_weighted_kappa_mean']:.3f}")

    def predict_ridge(X_tr, y_tr, X_va):
        scaler = StandardScaler().fit(X_tr)
        reg = Ridge(alpha=1000.0).fit(scaler.transform(X_tr), y_tr)
        return np.clip(np.round(reg.predict(scaler.transform(X_va))), 0, 4).astype(int)
    results["regression_to_grade_ridge_alpha1000"] = _cv_scores(
        predict_ridge, X, X_flip, y, folds)
    print("CV ridge-to-grade: QWK "
          f"{results['regression_to_grade_ridge_alpha1000']['cv_quadratic_weighted_kappa_mean']:.3f}")

    def predict_cumulative(X_tr, y_tr, X_va):
        scaler = StandardScaler().fit(X_tr)
        cum = []
        for k in range(4):
            clf = LogisticRegression(C=0.01, max_iter=1000, tol=1e-3, class_weight="balanced")
            clf.fit(scaler.transform(X_tr), (y_tr > k).astype(int))
            cum.append(clf.predict_proba(scaler.transform(X_va))[:, 1])
        cum = np.minimum.accumulate(np.array(cum).T, axis=1)
        probs = np.zeros((len(X_va), 5))
        probs[:, 0] = 1 - cum[:, 0]
        probs[:, 1:4] = cum[:, :3] - cum[:, 1:]
        probs[:, 4] = cum[:, 3]
        return np.argmax(np.clip(probs, 0, None), axis=1)
    results["cumulative_binary_logistic_C_0.01"] = _cv_scores(
        predict_cumulative, X, X_flip, y, folds)
    print("CV cumulative ordinal: QWK "
          f"{results['cumulative_binary_logistic_C_0.01']['cv_quadratic_weighted_kappa_mean']:.3f}")

    best_C = max(C_GRID, key=lambda C: results[f"logistic_regression_C_{C}"]
                 ["cv_quadratic_weighted_kappa_mean"])
    return results, best_C


def run(smoke=False, use_cache=True):
    train = load_split(TRAIN_PARQUET, "train")
    test = load_split(TEST_PARQUET, "test")
    if smoke:
        # Deterministic small subset: first 15 train / 6 test images per grade.
        train = [r for g in range(5)
                 for r in [x for x in train if x["label"] == g][:15]]
        test = [r for g in range(5)
                for r in [x for x in test if x["label"] == g][:6]]
        use_cache = False
    splits = {"train": train, "test": test}
    labels = {name: np.array([r["label"] for r in recs]) for name, recs in splits.items()}
    for name in splits:
        print(name, summarise(splits[name]))

    net = build_backbone()
    feats, feats_flip = get_features(net, splits, use_cache=use_cache)

    cv_results, best_C = cross_validate_heads(feats["train"], feats_flip, labels["train"])
    print(f"Selected logistic C={best_C} by cross-validation QWK")

    # Final head: all official-train images + flipped copies.
    X_train = np.concatenate([feats["train"], feats_flip])
    y_train = np.concatenate([labels["train"], labels["train"]])
    scaler, clf = fit_lr(X_train, y_train, best_C)
    test_probs = clf.predict_proba(scaler.transform(feats["test"]))
    test_metrics = compute_metrics(labels["test"], test_probs)
    print("test", json.dumps(test_metrics, indent=1))

    results = {
        "dataset": {
            "name": "IDRiD disease grading (Indian Diabetic Retinopathy Image Dataset)",
            "official_train": summarise(train),
            "official_test": summarise(test),
            "licence": "CC BY 4.0 (original release and HF conversion)",
            "patient_eye_ids_available": False,
        },
        "protocol": "Stratified 5-fold cross-validation (seed 42) inside the official "
                    "train split for model selection; final head retrained on all "
                    "official-train images; official test split evaluated once. "
                    "Image-level splits: no patient/eye IDs are available, so "
                    "same-patient leakage across folds/splits cannot be ruled out.",
        "model": {
            "backbone": "MobileNetV2 (ImageNet-pretrained, frozen), 224x224 input, "
                        "black-border crop",
            "head": f"Multinomial logistic regression (C={best_C} selected by CV, "
                    "class_weight=balanced) on standardised 1280-d pooled features",
            "augmentation": "Horizontal flip (training images only, via flipped "
                            "features; flipped copies stay in the same CV fold)",
            "seed": 42,
            "smoke_run": smoke,
        },
        "cross_validation_official_train": cv_results,
        "selected_C": best_C,
        "test": test_metrics,
    }

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    out_json = os.path.join(ROOT, "results",
                            "metrics_smoke.json" if smoke else "metrics.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print("Wrote", out_json)
    if smoke:
        return results

    # Save the exact evaluated head for explain.py (scaler folded in:
    # logit = w.((f-mu)/sigma)+b = (w/sigma).f + (b - sum(w*mu/sigma))).
    w = clf.coef_ / scaler.scale_
    b = clf.intercept_ - np.sum(clf.coef_ * scaler.mean_ / scaler.scale_, axis=1)
    np.savez(HEAD_PATH, weight=w, bias=b, grade_names=np.array(GRADE_NAMES))
    print("Wrote", HEAD_PATH, "(gitignored model weights)")

    # --- Figures ---
    fig_grade_distribution(
        {f"Train, official ({len(train)})": summarise(train),
         f"Test, official ({len(test)})": summarise(test)},
        os.path.join(ROOT, "figures", "grade_distribution.svg"),
    )
    fig_confusion_matrix(
        test_metrics,
        os.path.join(ROOT, "figures", "confusion_matrix.svg"),
        "Confusion matrix — official test split (103 images)",
    )
    examples = []
    for g in range(5):
        rec = next(r for r in test if r["label"] == g)
        examples.append((preprocess(decode_image(rec)),
                         f"Grade {g}\n{GRADE_NAMES[g]}"))
    fig_examples_per_grade(
        examples, os.path.join(ROOT, "figures", "examples_per_grade.svg")
    )

    # --- Grad-CAM examples against the exact evaluated classifier ---
    cam = GradCAM(net, w, b)
    y_true, y_pred = labels["test"], np.argmax(test_probs, axis=1)
    conf = test_probs.max(axis=1)
    picks_spec = []
    for g in (0, 2, 4):  # correct examples spanning the severity range
        correct = [i for i in range(len(test)) if y_true[i] == g and y_pred[i] == g]
        if correct:
            picks_spec.append((f"Grade {g}, correct", max(correct, key=lambda i: conf[i])))
    # Most confident referable miss (true >=2 read as <2) — the costly error.
    misses = [i for i in range(len(test)) if y_true[i] >= 2 and y_pred[i] < 2]
    if misses:
        i = max(misses, key=lambda i: conf[i])
        picks_spec.append((f"Grade {y_true[i]} read as {y_pred[i]} (referable miss)", i))
    wrong = [i for i in range(len(test)) if y_pred[i] != y_true[i]]
    if wrong:
        i = max(wrong, key=lambda i: conf[i])
        if all(i != j for _, j in picks_spec):
            picks_spec.append(
                (f"Grade {y_true[i]} read as {y_pred[i]} (mistake)", i))

    examples, picks = [], []
    for caption, i in picks_spec:
        p, cam_map, used, display = cam(decode_image(test[i]))
        examples.append((display, cam_map,
                         f"{caption}\np(grade {used})={p[used]:.2f}"))
        picks.append({
            "caption": caption,
            "image_id": test[i]["image_id"],
            "true_grade": int(y_true[i]),
            "predicted_grade": int(used),
            "probabilities": {f"grade_{k}": float(p[k]) for k in range(5)},
        })
    fig_gradcam(examples, os.path.join(ROOT, "figures", "gradcam_examples.svg"))
    results["gradcam_examples"] = picks
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print("Figures written to figures/")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny subset pipeline check")
    ap.add_argument("--no-cache", action="store_true", help="recompute features")
    args = ap.parse_args()
    run(smoke=args.smoke, use_cache=not args.no_cache)
