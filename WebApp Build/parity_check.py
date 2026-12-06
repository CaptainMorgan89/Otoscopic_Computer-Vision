"""Checks that this software gives the same answers as the notebook on the test images.

Cell 8b copies test_predictions.csv (the notebook's own predictions) into export/.
Run:  python parity_check.py            (all test images)
      python parity_check.py 100        (first 100 only, quicker)
Small probability differences are normal (the notebook used the GPU, this runs on the CPU).
The predicted classes should be the same for practically every image.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from predictor import OtoPredictor, load_image

here = Path(__file__).parent
ref_file = here / "export" / "test_predictions.csv"
if not ref_file.exists():
    sys.exit("export/test_predictions.csv is missing. Run Cell 8a and Cell 8b of the notebook first.")

predictor = OtoPredictor(here / "export")
ref = pd.read_csv(ref_file)
if len(sys.argv) > 1:
    ref = ref.head(int(sys.argv[1]))
prob_cols = [f"prob_{i}" for i in range(len(predictor.classes))]

same, max_diff, missing = 0, 0.0, []
for start in range(0, len(ref), 32):
    chunk = ref.iloc[start:start + 32]
    images, keep = [], []
    for i, p in zip(chunk.index, chunk["path"]):
        try:
            images.append(load_image(p))
            keep.append(i)
        except Exception:
            missing.append(p)
    if not images:
        continue
    out = predictor.predict_batch(images, apply_exif=False)          # no EXIF turning, to copy the notebook exactly
    for i, r in zip(keep, out):
        mine = np.array([r["probabilities"][c] for c in predictor.classes])
        same += int(np.argmax(mine) == int(ref.loc[i, "y_pred"]))
        max_diff = max(max_diff, float(np.abs(mine - ref.loc[i, prob_cols].to_numpy(dtype=float)).max()))

n = len(ref) - len(missing)
print(f"Images compared: {n}" + (f" ({len(missing)} files not found)" if missing else ""))
print(f"Same predicted class as the notebook: {same} of {n} ({same / max(n, 1) * 100:.2f}%)")
print(f"Largest difference in any class probability: {max_diff:.6f}")
