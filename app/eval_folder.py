"""Test the current model on a folder of NEW photos (second-day generalization test).

Run from ~/solar_project with the venv active:
    python app/eval_folder.py PHOTOS_DIR

PHOTOS_DIR must have sub-folders whose names contain "clean" or "dust"
(for example clean/, dusty/, or clean_day2/, dust_light/). Sub-sub-folders are fine.

Photos that are 1280x720 raw frames go through the ROI crop, same as the live
camera. Any other size is treated as an already-cropped panel image.
Nothing is trained or changed. Results go to captures/eval_<folder>.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "training"))

from app.capture_check import (  # noqa: E402
    FRAME_SIZE,
    OUTPUT_DIR,
    crop_panel,
    dusty_probability,
    load_model,
)
from app.config import DUSTY_THRESHOLD  # noqa: E402

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def true_label(path: Path, root: Path) -> str | None:
    """clean or dusty, taken from the folder names between root and the file."""
    for part in path.relative_to(root).parts[:-1]:
        name = part.lower()
        if "clean" in name:
            return "clean"
        if "dust" in name:
            return "dusty"
    return None


def panel_image(frame: np.ndarray) -> np.ndarray:
    if frame.shape[:2] == (FRAME_SIZE[1], FRAME_SIZE[0]):
        return crop_panel(frame)
    return frame


def metrics(rows: list[dict], threshold: float) -> tuple[int, int, int, int]:
    tp = sum(1 for r in rows if r["true"] == "dusty" and r["score"] >= threshold)
    fn = sum(1 for r in rows if r["true"] == "dusty" and r["score"] < threshold)
    fp = sum(1 for r in rows if r["true"] == "clean" and r["score"] >= threshold)
    tn = sum(1 for r in rows if r["true"] == "clean" and r["score"] < threshold)
    return tp, fn, fp, tn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    arguments = parser.parse_args()
    root = arguments.folder.resolve()

    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTENSIONS)
    if not files:
        sys.exit(f"No photos found in {root}")

    model, labels, temperature, transform = load_model()
    rows = []
    skipped = 0
    for index, path in enumerate(files, 1):
        label = true_label(path, root)
        frame = cv2.imread(str(path))
        if label is None or frame is None:
            skipped += 1
            continue
        score = dusty_probability(model, labels, temperature, transform, panel_image(frame))
        rows.append({"file": str(path.relative_to(root)), "true": label, "score": score})
        if index % 50 == 0:
            print(f"  {index}/{len(files)} done")

    if not rows:
        sys.exit("No labelled photos. Folder names need 'clean' or 'dust' in them.")

    tp, fn, fp, tn = metrics(rows, DUSTY_THRESHOLD)
    total = len(rows)
    clean_scores = [r["score"] for r in rows if r["true"] == "clean"]
    dusty_scores = [r["score"] for r in rows if r["true"] == "dusty"]

    print(f"\nPhotos used: {total}  (skipped {skipped})")
    print(f"Threshold: {DUSTY_THRESHOLD}")
    print(f"Accuracy: {(tp + tn) / total * 100:.1f}%")
    print("                 predicted clean   predicted dusty")
    print(f"  true clean     {tn:>15}   {fp:>15}   <- false alarms (needless cleaning)")
    print(f"  true dusty     {fn:>15}   {tp:>15}   <- missed dust")
    if clean_scores:
        print(f"Mean p_dusty on clean photos: {np.mean(clean_scores):.3f}")
    if dusty_scores:
        print(f"Mean p_dusty on dusty photos: {np.mean(dusty_scores):.3f}")

    print("\nThreshold sweep (does a different threshold work better?):")
    for threshold in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        a, b, c, d = metrics(rows, threshold)
        print(f"  {threshold:.1f}: accuracy {(a + d) / total * 100:5.1f}%  missed {b}  false alarms {c}")

    wrong = [
        r for r in rows
        if (r["true"] == "dusty") != (r["score"] >= DUSTY_THRESHOLD)
    ]
    wrong.sort(key=lambda r: abs(r["score"] - DUSTY_THRESHOLD), reverse=True)
    print(f"\nWorst mistakes (up to 10 of {len(wrong)}):")
    for r in wrong[:10]:
        print(f"  {r['file']}  true={r['true']}  p_dusty={r['score']:.3f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / f"eval_{root.name}.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "true", "score"])
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "score": round(r["score"], 4)})
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
