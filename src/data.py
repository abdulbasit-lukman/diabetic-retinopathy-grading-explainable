"""Dataset loading and splitting for IDRiD disease grading.

IDRiD (Indian Diabetic Retinopathy Image Dataset, Porwal et al. 2018,
IEEE Dataport DOI 10.21227/H25W98) is released under CC BY 4.0. The
disease-grading portion contains 516 colour fundus photographs graded
0-4 for diabetic retinopathy severity, with an official 413-image train
split and 103-image test split. I download a Hugging Face parquet
conversion (amin-nejad/idrid-disease-grading, also CC BY 4.0) because it
needs no account; the raw images are not redistributed in this repo
(``data/`` is gitignored).

Important caveat: the conversion carries no patient or eye identifiers,
so I cannot verify that both eyes of one patient (or repeat images of
one eye) stay on the same side of a split. I therefore keep the official
test split untouched, do model selection by cross-validation inside the
official train split only, and state the leakage caveat wherever results
are reported.
"""
from __future__ import annotations

import io
from collections import Counter

from PIL import Image

GRADES = [0, 1, 2, 3, 4]
GRADE_NAMES = [
    "No DR",
    "Mild NPDR",
    "Moderate NPDR",
    "Severe NPDR",
    "Proliferative DR",
]
GRADE_SHORT = ["0 No DR", "1 Mild", "2 Moderate", "3 Severe", "4 Proliferative"]


def _decode_image(value) -> Image.Image:
    """Decode an HF parquet image cell ({'bytes': ..., 'path': ...} or bytes)."""
    if isinstance(value, dict):
        raw = value.get("bytes")
        if raw is None:
            raise ValueError("Image cell has no embedded bytes")
    else:
        raw = value
    img = Image.open(io.BytesIO(raw))
    # Source photos are 4288x2848 but the model input is 224x224. JPEG
    # draft mode decodes at a reduced scale (~1/4), which is still far
    # above model resolution and keeps CPU/memory use modest.
    img.draft("RGB", (1024, 1024))
    return img.convert("RGB")


def load_split(parquet_path: str, split_name: str) -> list[dict]:
    """Return [{image_id, label, official_split, _image_cell}] for one parquet."""
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    cols = set(table.column_names)
    if not {"image", "label"} <= cols:
        raise ValueError(f"Parquet is missing image/label; found {sorted(cols)}")
    records = []
    for i, row in enumerate(table.to_pylist()):
        label = int(row["label"])
        if label not in GRADES:
            raise ValueError(f"Unexpected grade {label} at row {i}")
        records.append(
            {
                "image_id": f"{split_name}-{i:04d}",
                "label": label,
                "official_split": split_name,
                "_image_cell": row["image"],
            }
        )
    return records


def decode_image(record: dict) -> Image.Image:
    return _decode_image(record["_image_cell"])




def summarise(records) -> dict:
    labels = Counter(r["label"] for r in records)
    return {
        "images": len(records),
        **{f"grade_{g}": labels.get(g, 0) for g in GRADES},
    }
