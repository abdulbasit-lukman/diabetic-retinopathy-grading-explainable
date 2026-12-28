# Design notes

## The one-sentence version
I trained a lightweight image model to grade diabetic retinopathy
severity (0 = no DR through 4 = proliferative DR) from a colour fundus
photograph, evaluated it on the official IDRiD test split, and built an
`explain.py` tool that reports the grade, its probability, a Grad-CAM
highlight and a structured plain-language explanation — with
not-a-diagnosis framing throughout.

## Why IDRiD, and why not the bigger datasets first
APTOS 2019 and EyePACS are much larger, but their original access route
is Kaggle competition data and the licence position of the many mirrors
is murky: mirrors variously claim MIT or Apache-2.0 for images whose
original competition terms I could not verify as granting those rights.
IDRiD is smaller (516 graded images) but its licence is unambiguous —
CC BY 4.0 on the original IEEE Dataport release (DOI 10.21227/H25W98)
and on the Hugging Face parquet conversion I downloaded, no account
needed. For a portfolio project that other people should be able to
reproduce and reuse, a clean licence and an official held-out test
split beat raw size. The cost is real and stated in the README: 413
training images, only 20 of them grade 1 (mild), and wide uncertainty
on every test metric.

## Why the split protocol looks like this
IDRiD ships an official 413/103 train/test split, so the test set is
held out untouched and evaluated once for the headline model.
Model selection uses stratified 5-fold cross-validation (seed 42)
inside the official train split only — a 61-image validation carve-out
would be too noisy with only 20 grade-1 training images — and the final
head is retrained on all 413 training images. The headline head family
(balanced multinomial logistic regression) was fixed in advance, with
only its regularisation strength C chosen by CV, so test results were
not used to shop for the best-looking test number.

The weakness I cannot fix: the conversion carries no patient or eye
identifiers. Fundus datasets often contain both eyes of a patient, and
the two eyes of one person are correlated. If fellow eyes straddle my
cross-validation folds (or the official train/test boundary), my CV
metrics are optimistic to an unknown degree. This may be exactly what
happened: CV QWK was 0.765 but official-test QWK was 0.496. Split
difficulty shift and small-sample noise (103 test images) are also
plausible contributors, and I cannot separate the three with the data
available — which is why the README leads with the test number. I state this in the
README, in `src/data.py` and in `results/metrics.json` rather than
pretending an image-level split is a patient-level split.

## Why MobileNetV2 + logistic regression
- MobileNetV2 is a small convolutional network (~3.5M parameters)
  designed for phones. The whole pipeline trains on CPU with no GPU,
  which makes it reproducible for anyone, including clinics and
  students without cloud credits.
- It was pretrained on ImageNet. With 413 training images I only train
  a logistic-regression head on its 1280 pooled features; fine-tuning
  the backbone on this little data would mostly memorise it.
- `class_weight="balanced"` because grade 1 has 20 training images
  against 136 for grade 2. Without it, the head can buy accuracy by
  almost never predicting mild disease — exactly the early stage
  screening most wants to catch.
- Horizontal-flip augmentation (training only): a flipped fundus photo
  resembles the fellow eye, so it does not create anatomically
  impossible images.
- Preprocessing is one step — crop the black surround, resize to
  224×224. I deliberately did not stack colour-normalisation tricks
  (Ben Graham subtraction, CLAHE) that are popular in Kaggle solutions:
  at this sample size I cannot validate each choice, and a simple
  inspectable pipeline is easier to reason about and to port.

## Why these metrics
- **Quadratic weighted kappa (primary).** Grades are ordered: calling a
  grade-0 eye "proliferative" is far worse than calling it "mild".
  QWK penalises distant disagreements quadratically and corrects for
  chance agreement. It is also the metric the APTOS competition used,
  so numbers are comparable in kind (not in difficulty) with that
  literature.
- **Accuracy and macro-F1** alongside, because QWK alone hides how
  often the exact grade is right and how rare grades fare.
- **Per-grade recall.** Of the eyes that truly are grade 3, how many
  did I catch? This is the clinically legible number, and grade 1
  recall is where I expect — and report — weakness.
- **Referable DR (grade ≥ 2) sensitivity/specificity.** Moderate-or-worse
  is the usual screening referral threshold, so this summarises the
  error that matters most: referable disease read as non-referable.
  It is a research summary, not a referral rule.
- **Mean absolute grade error / within-one-grade rate**, because
  "off by one grade" and "off by three" are different failures.

## Ordinal-aware alternatives I compared
Treating five ordered grades as five unrelated categories wastes
information, so by cross-validation I compared: (1) regression-to-grade
(Ridge predicting the numeric grade, rounded; CV QWK 0.765) and (2) a
cumulative-link style head — four binary logistic regressions for
P(grade > k) combined into grade probabilities (CV QWK 0.780, the best
of the three). The headline multinomial head scored 0.765. I kept it
as the headline because that family was pre-declared and gives direct
class probabilities for `explain.py`; the cumulative head winning in CV
is a finding to report and the clearest next iteration, not a reason
to quietly swap the model and re-read the test set.

## Grad-CAM — what it does and does not prove
Grad-CAM highlights regions that most increased the predicted grade's
score. IDRiD's grading set has no lesion masks, so unlike a
segmentation dataset I cannot measure highlight/lesion agreement
quantitatively; the figure shows correct examples across the severity
range plus the most confident referable miss (grade 2 read as 0 with
p=0.94), and `explain.py`
describes the highlight's location (quadrant, central vs peripheral,
spread) in words. The model does not detect or name lesions —
haemorrhages, exudates, microaneurysms, neovascularisation — and a
highlight over the optic disc or a vessel arcade — which is what I
actually observed on the verified sample image, whose highlight peaked
over the disc/vessel arcades rather than obviously on lesions — may
mean the model is using anatomy or image artefacts as a shortcut. Saliency is a prompt
for an ophthalmologist's review, not proof of clinical reasoning.

## Limitations to state before anyone asks
1. **Not a diagnostic device.** No clinical validation, no calibration
   study, no regulatory approval. Research and education only;
   `explain.py` says so in every output and directs real patients to a
   proper screening pathway.
2. **Tiny, single-site dataset.** 516 images from one eye clinic in
   Nanded, India, one camera type (Kowa VX-10 alpha, 50° field of
   view). Performance on Nigerian cameras, phone-based fundus imaging,
   other populations or other image-quality distributions is unproven —
   camera/site domain shift is the expected failure mode.
3. **No patient/eye IDs**, so same-patient leakage across splits cannot
   be ruled out (above).
4. **Grade 1 is rare** (20/516 images), so mild disease — the stage
   where early detection helps most — is the least reliable grade, and
   its test recall rests on 5 images.
5. **Label noise.** DR grades come from human graders applying the
   ICDR scale; adjacent-grade disagreement between graders is well
   documented, so some "errors" are borderline cases. A single label
   per image hides that uncertainty.
6. **Frozen backbone, 224×224 input.** Microaneurysms are a few pixels
   wide in the original 4288×2848 photos and largely vanish at model
   resolution. Fine-tuning, larger inputs and lesion-aware training
   would likely help; this is the lightweight CPU baseline.
7. **Uncalibrated probabilities.** The confidence `explain.py` prints
   is the model's own probability, not a measured accuracy.

## Likely questions and short answers
- "Why is your QWK lower than Kaggle winners (~0.93)?" — Those models
  fine-tune large networks on 3,662 APTOS training images (and often
  EyePACS pretraining). Mine is a frozen phone-sized backbone trained
  on 413 images from a different, smaller dataset — and my
  official-test QWK is 0.50, with a CV/test gap discussed above. The gap is expected;
  the point is an honest, reproducible baseline with a clean licence.
- "Can it diagnose diabetic retinopathy?" — No. It grades one
  photograph in a research setting. Diagnosis needs clinical
  examination, both eyes, history and a validated pathway.
- "Why not just use APTOS?" — Licence clarity and an official test
  split (above). APTOS as an external validation set — or IDRiD as
  external validation for an APTOS-trained model — is the natural next
  step, with the licence question resolved first.
- "What would make this stronger?" — Patient-level splits, more grade-1
  images, fine-tuning with proper augmentation, calibration, Grad-CAM
  reviewed against lesion annotations by an ophthalmologist, and
  external validation on images from a different camera and country —
  a Nigerian cohort would be the meaningful test for the setting I
  care about.
