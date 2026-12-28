# Diabetic Retinopathy Severity Grading from Fundus Photographs, with Explainability

**Question:** Can a lightweight transfer-learning model grade diabetic
retinopathy (DR) severity 0–4 from a colour fundus photograph — how well
does it do on the **official held-out test split**, and can its
predictions be explained in plain language with a Grad-CAM highlight a
human reviewer can inspect?

The honest headline is a gap: cross-validation inside the training split
suggests quadratic weighted kappa (QWK) ≈ 0.76, but the official test
split gives **QWK 0.50**. I report both, discuss why they differ
(fellow-eye leakage in my folds cannot be ruled out; the official test
set may also be harder), and treat the test number as the estimate that
matters. A model that only reported the cross-validation number would
look much better and mean much less.

> **Not a diagnostic device.** This is a research and education model
> trained on 413 images from one Indian dataset. It must not be used to
> diagnose, screen, refer or treat anyone. Diabetic eye disease needs
> assessment by an ophthalmologist or trained retinal grader through a
> proper screening pathway — regardless of what this model outputs.

## Headline results (official test split, 103 images)

Grades: 0 No DR · 1 Mild NPDR · 2 Moderate NPDR · 3 Severe NPDR ·
4 Proliferative DR. Test support: 34 / 5 / 32 / 19 / 13.

| Metric | Official test | 5-fold CV on train (for comparison) |
|---|---|---|
| Quadratic weighted kappa (primary) | **0.496** | 0.765 ± 0.017 |
| Accuracy | **0.447** | 0.583 |
| Macro F1 | **0.360** | — |
| Mean absolute grade error | **0.903 grades** | — |
| Within one grade | **0.728** | — |

Per-grade test performance:

| Grade | Support | Precision | Recall (sensitivity) | F1 |
|---|---|---|---|---|
| 0 No DR | 34 | 0.581 | 0.529 | 0.554 |
| 1 Mild NPDR | 5 | 0.000 | **0.000** | 0.000 |
| 2 Moderate NPDR | 32 | 0.405 | 0.531 | 0.459 |
| 3 Severe NPDR | 19 | 0.412 | 0.368 | 0.389 |
| 4 Proliferative DR | 13 | 0.571 | 0.308 | 0.400 |

Confusion matrix (rows = true, columns = predicted, grades 0–4):
`[[18,4,11,1,0],[3,0,2,0,0],[5,2,17,6,2],[3,0,8,7,1],[2,0,4,3,4]]`.

**Referable DR (grade ≥ 2)** — the usual screening referral threshold —
on the test split: sensitivity **0.813** (52/64 referable eyes caught,
12 missed), specificity **0.641** (25/39 non-referable correctly not
referred, 14 false alarms). That sensitivity is far below what a real
screening programme requires; this model is not close to deployable,
and the numbers say so plainly.

**Reading the CV/test gap honestly:** three explanations are plausible
and I cannot separate them with the data available. (1) *Leakage in my
cross-validation:* the dataset conversion carries no patient/eye IDs,
and fundus collections often contain both eyes of a patient — if fellow
eyes straddle my CV folds, CV is optimistic. The official split may be
patient-disjoint, which would make the test number the honest one.
(2) *Case-mix / difficulty shift* between the official splits.
(3) *Small-sample noise:* 103 test images (only 5 grade-1) means every
test metric carries wide uncertainty. What I can rule out is test-set
shopping: the test split was evaluated once, for the final model, after
all selection was done by cross-validation. Full numbers in
[`results/metrics.json`](results/metrics.json).

![Grade distribution](figures/grade_distribution.svg)
![Example fundus photograph per grade](figures/examples_per_grade.svg)
![Confusion matrix](figures/confusion_matrix.svg)

## Ordinal-aware head comparison (cross-validation only)

Grades are ordered, so I compared the headline multinomial logistic
head against two ordinal-aware alternatives by 5-fold CV inside the
official train split (never on test):

| Head | CV QWK (mean ± std) | CV accuracy |
|---|---|---|
| Logistic regression, C=0.03 (headline, C chosen by CV) | 0.765 ± 0.017 | 0.583 |
| Regression-to-grade (Ridge, α=1000, rounded) | 0.765 ± 0.032 | 0.467 |
| Cumulative binary logistic P(grade > k), C=0.01 | **0.780 ± 0.027** | **0.605** |

The cumulative ordinal head was best in cross-validation. I kept the
multinomial head as the headline because that family was declared in
advance and gives direct class probabilities for `explain.py`; swapping
models after seeing comparisons would need a fresh held-out evaluation
to stay honest. Making the cumulative head the primary model — with
Grad-CAM adapted to it — is the clearest next iteration.

## Explainability: `explain.py` and Grad-CAM

```bash
python explain.py path/to/fundus.jpg --out overlay.png
```

This prints the predicted grade and what it means, all five grade
probabilities, the combined referable (grade ≥ 2) probability, a
plain-language description of where the Grad-CAM highlight falls
(quadrant, central vs peripheral, spread), image-quality warnings, the
model's limitations, and a not-a-diagnosis / refer-to-ophthalmologist
note. It also saves a side-by-side overlay PNG. Verified on a held-out
test image (true grade 2): predicted grade 2, probability 0.92,
referable probability 0.998 — with the highlight peaking over the optic
disc and vessel arcades rather than obviously on lesions, which is
exactly the kind of shortcut behaviour a reviewer needs to see.

![Grad-CAM examples](figures/gradcam_examples.svg)

Examples are from the official test split: correct grade 0, 2 and 4
predictions, the most confident referable miss (grade 2 read as 0,
p=0.94) and a confident adjacent-grade mistake (grade 2 read as 3,
p=0.99). Two warnings from these figures: probabilities are extreme
(several ≈ 0.99, including mistakes — the head is overconfident and
uncalibrated), and highlights often sit on the optic disc / vessel
arcades. The model does not detect or name lesions (microaneurysms,
haemorrhages, exudates, neovascularisation); Grad-CAM here is a prompt
for human review, not a lesion map and not proof of clinical reasoning.
IDRiD's grading set has no lesion masks, so highlight/lesion agreement
cannot be measured quantitatively the way a segmentation dataset allows.

## Dataset

IDRiD disease grading (Indian Diabetic Retinopathy Image Dataset):
516 colour fundus photographs (4288×2848, macula-centred, 50° field of
view, Kowa VX-10 alpha camera) from an eye clinic in Nanded,
Maharashtra, India, graded 0–4 by medical experts on the International
Clinical Diabetic Retinopathy scale. Official split: 413 train
(134/20/136/74/49 per grade) and 103 test (34/5/32/19/13). Verified on
download: 516 images, grade totals 168/25/168/93/62.

- Original release: Porwal et al. 2018, IEEE Dataport,
  DOI 10.21227/H25W98 — https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid
- Download used here (parquet conversion, no account needed):
  https://huggingface.co/datasets/amin-nejad/idrid-disease-grading
- Challenge page: https://idrid.grand-challenge.org/Data/
- **Licence: CC BY 4.0**, stated on the original release, the challenge
  page and the conversion. This licence clarity is why I chose IDRiD
  over the larger APTOS 2019 / EyePACS corpora, whose original access
  is Kaggle competition data and whose many mirrors claim licences
  (MIT, Apache-2.0) I could not verify against the original terms.
  Raw images are **not redistributed** in this repo (`data/` is
  gitignored); download them from the link above and cite Porwal et al.

**Patient/eye leakage caveat:** the conversion carries no patient or
eye identifiers, so I cannot verify that both eyes of one patient stay
on the same side of any split. My cross-validation is therefore
image-level and may be optimistic (see the CV/test gap above). The
official test split is used exactly as released.

## Method

1. **Protocol:** stratified 5-fold cross-validation (seed 42) inside the
   official train split for all model selection; final head retrained
   on all 413 training images; official test split (103) evaluated
   once. Flipped copies stay in the same CV fold as their original.
2. **Preprocessing:** crop the black surround (the circular fundus
   field), resize to 224×224. No colour-normalisation stack — one
   simple, inspectable pipeline at this sample size.
3. **Model:** MobileNetV2 pretrained on ImageNet, backbone frozen,
   1280-d pooled features → multinomial logistic regression
   (standardised features, C=0.03 chosen by CV from
   {0.003, 0.01, 0.03, 0.1}, `class_weight="balanced"` so the head
   cannot buy accuracy by under-calling rare grades — grade 1 has only
   20 training images). MobileNetV2 (~3.5M parameters) keeps the
   pipeline trainable on CPU.
4. **Augmentation:** horizontal flips of training images only (a
   flipped fundus photo resembles the fellow eye). No augmentation
   touches the test split.
5. **Metrics:** quadratic weighted kappa (primary — distant grade
   errors are penalised quadratically), accuracy, macro-F1, per-grade
   recall, mean absolute grade error, within-one-grade rate, and
   referable-DR (grade ≥ 2) sensitivity/specificity.
6. **Explainability:** Grad-CAM on the final convolutional block
   against the exact evaluated classifier (scaler folded into the head
   weights), plus the structured plain-language output in
   `explain.py`, including image-quality warnings for dark, washed-out,
   tiny or apparently non-fundus inputs.

## Limitations

- **Not a diagnostic device** (see the note at the top). Referable-DR
  sensitivity of 0.81 and grade-1 recall of 0.00 on test are not
  screening-grade numbers.
- **CV/test gap (QWK 0.76 vs 0.50)** — possible fellow-eye leakage in
  CV, split difficulty shift, and small-sample noise, in unknown
  proportions. Trust the test number; treat CV as a model-selection
  signal only.
- **Single site, single camera, one country.** Images come from one
  clinic in Nanded, India, on one camera model, expert-verified as
  adequate quality. Camera/site domain shift — different cameras,
  phone-based fundus imaging, poorer image quality, other populations
  (including Nigerian clinics) — is the expected failure mode and is
  completely untested here.
- **Tiny and imbalanced data:** 413 training images, 20 of them grade
  1; 5 grade-1 test images. Mild disease — where early detection helps
  most — is exactly what this model cannot currently grade.
- **Label noise:** grades are human judgements on the ICDR scale;
  adjacent-grade disagreement between graders is well documented, and
  a single label per image hides that uncertainty. Some "errors" are
  borderline cases.
- **Frozen backbone, 224×224 input:** microaneurysms a few pixels wide
  in the originals largely vanish at model resolution. Fine-tuning,
  larger inputs and lesion-aware training would likely help; this is
  the lightweight, CPU-trainable baseline.
- **Overconfident, uncalibrated probabilities;** Grad-CAM highlights
  frequently cover the optic disc/vessels rather than lesions.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data
curl -L -o data/idrid_train.parquet \
  https://huggingface.co/datasets/amin-nejad/idrid-disease-grading/resolve/main/data/train-00000-of-00001-d81b05cdbfbe95cd.parquet
curl -L -o data/idrid_test.parquet \
  https://huggingface.co/datasets/amin-nejad/idrid-disease-grading/resolve/main/data/test-00000-of-00001-3eaaa0286c6f240e.parquet
.venv/bin/python train.py --smoke   # tiny subset, verifies the pipeline
.venv/bin/python train.py           # full run; features cached in data/
.venv/bin/python explain.py path/to/fundus.jpg --out overlay.png
```

Compute note: the full run here was CPU-only on a shared VM. Feature
extraction for 929 image passes (413 train + 413 flipped + 103 test)
dominated (~9 minutes under contention); with the feature cache
present, cross-validation, final training and figure generation take a
few minutes. Model weights (`models/head.npz`) are gitignored and are
regenerated by `train.py`; `explain.py` needs them.

## Key takeaways

- Evaluation design can matter more than model choice: the same model
  scores QWK 0.76 in image-level cross-validation and 0.50 on the
  official test split. Reporting both — and saying why they may
  differ — is more credible than reporting the bigger one.
- Licence clarity is a legitimate dataset-selection criterion. IDRiD's
  CC BY 4.0 and official test split beat larger corpora whose mirror
  licences I could not verify, at a real cost in sample size that
  shows up in the grade-1 results.
- Ordinal structure helps: the cumulative P(grade > k) head beat the
  multinomial head in cross-validation, which matches the clinical
  reality that grades are ordered, not five unrelated categories.
- Per-grade recall and referable-DR sensitivity communicate clinical
  risk better than accuracy: grade-1 recall 0.00 and 12 missed
  referable eyes are the numbers that matter in this report.
- Explainability must include failures and shortcut behaviour
  (confident mistakes, highlights on the optic disc), or it is
  marketing.

Design notes: [`NOTES.md`](NOTES.md).

## Possible next steps

Cumulative ordinal head as the primary model with adapted Grad-CAM and
a fresh held-out evaluation; patient-level splits if identifiers become
available; fine-tuning with stronger augmentation and larger inputs;
calibration; external validation on a different camera/country dataset
(APTOS or Messidor, once licence terms are resolved) and ideally a
Nigerian cohort; and Grad-CAM review against lesion annotations by an
ophthalmologist before any claim beyond this dataset.
