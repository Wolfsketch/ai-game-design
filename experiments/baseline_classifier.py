"""experiments/baseline_classifier.py — Original flattened-pixel logistic regression classifier.

This was the first training script (scripts/train_tile_classifier.py).
Kept here for reference.  This is a proof-of-concept only:
  - Flattens 64×64 RGB images to 12288 floats
  - Trains Logistic Regression from sklearn

Limitations:
  - Not scale-invariant, not rotation-invariant
  - Dataset must be at least 4 images (2 per class)
  - Makes no use of the structured transform records or scoring data

For real training, use the LoRA export pipeline:
  python scripts/create_training_job.py create --type lora_asset_style
  python scripts/export_lora_dataset.py --output-dir outputs/lora_dataset
"""
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

DATASET_DIR = Path(__file__).parent.parent / "dataset"
IMAGE_SIZE  = (64, 64)


def load_images_from_folder(folder: Path, label: int):
    X, y = [], []
    for fp in folder.iterdir():
        if fp.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            continue
        img = Image.open(fp).convert("RGB").resize(IMAGE_SIZE)
        arr = np.array(img, dtype=np.float32) / 255.0
        X.append(arr.flatten())
        y.append(label)
    return X, y


good_X, good_y = load_images_from_folder(DATASET_DIR / "good_tiles", 1)
bad_X,  bad_y  = load_images_from_folder(DATASET_DIR / "bad_tiles",  0)

X = np.array(good_X + bad_X)
y = np.array(good_y + bad_y)

print(f"Totaal: {len(X)}  |  good: {len(good_X)}  |  bad: {len(bad_X)}")

if len(X) < 4:
    raise ValueError("Voeg eerst minstens een paar afbeeldingen toe aan good_tiles en bad_tiles.")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = LogisticRegression(max_iter=1000, C=0.1)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred, target_names=["bad", "good"], zero_division=0))
