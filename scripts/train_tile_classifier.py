from pathlib import Path
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

DATASET_DIR = Path("dataset")
IMAGE_SIZE = (64, 64)

def load_images_from_folder(folder: Path, label: int):
    X = []
    y = []

    for file_path in folder.iterdir():
        if file_path.suffix.lower() not in [".png", ".jpg", ".jpeg", ".webp"]:
            continue

        img = Image.open(file_path).convert("RGB")
        img = img.resize(IMAGE_SIZE)
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = arr.flatten()

        X.append(arr)
        y.append(label)

    return X, y

good_X, good_y = load_images_from_folder(DATASET_DIR / "good_tiles", 1)
bad_X, bad_y = load_images_from_folder(DATASET_DIR / "bad_tiles", 0)

X = np.array(good_X + bad_X)
y = np.array(good_y + bad_y)

print(f"Totaal aantal afbeeldingen: {len(X)}")
print(f"Good tiles: {len(good_X)}")
print(f"Bad tiles: {len(bad_X)}")

if len(X) < 4:
    raise ValueError("Voeg eerst minstens een paar afbeeldingen toe aan good_tiles en bad_tiles.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nResultaten:")
print(classification_report(y_test, predictions, target_names=["bad_tiles", "good_tiles"]))