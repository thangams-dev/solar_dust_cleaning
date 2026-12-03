import sys
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "training"))
import app.capture_check as cc
from app.eval_folder import panel_image

cc.labels_path_for = lambda p: ROOT / "model" / "labels_v2_own.json"
THRS = [0.3, 0.4, 0.5, 0.6, 0.7]
SETS = {
    "light_day1": ROOT / "own_photos/outdoor/outdoor_light",
    "light_day2": ROOT / "own_photos/outdoor/outdoor2_light",
    "ambiguous": ROOT / "own_photos/ambiguous_sparse",
}
for name in ["model_v2_own", "own_finetuned_v4"]:
    cc.MODEL_PATH = ROOT / "model" / f"{name}.pt"
    model, labels, temp, tf = cc.load_model()
    print(f"\n=== {name} (temp {temp:.3f}) ===")
    for sname, folder in SETS.items():
        scores = []
        for p in sorted(folder.rglob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                img = cv2.imread(str(p))
                if img is not None:
                    scores.append(cc.dusty_probability(model, labels, temp, tf, panel_image(img)))
        if not scores:
            print(sname, "no photos"); continue
        row = " ".join(f"{t}:{sum(s < t for s in scores)}" for t in THRS)
        print(f"{sname} n={len(scores)} | missed(score<thr) {row}")
