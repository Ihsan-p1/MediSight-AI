"""
Organise the downloaded Kaggle datasets into the layout dataset_loader expects:

    data/emotion/{train,test}/<class>/*.png
    data/fatigue/{Drowsy,Non Drowsy}/*.png
    data/pain/processed_proxy/{disgust,sadness,surprise}/*.png
"""

# Runnable either way: `python -m scripts.preprocess_data` (documented) or
# `python scripts/preprocess_data.py` (habit). The second puts scripts/ on sys.path instead of
# the repository root, so `medisight` would not import without this.
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))


import shutil
from pathlib import Path

RAW_DIR = Path("datasets")
PROCESSED_DIR = Path("data")

# CK+ expressions whose Action Units overlap with pain. This is a proxy, not
# clinical pain data - UNBC-McMaster requires a manual access agreement.
PAIN_PROXY_CLASSES = ["disgust", "sadness", "surprise"]


def organize_emotion():
    print("\n--- Emotion (FER2013) ---")
    target_dir = PROCESSED_DIR / "emotion"
    target_dir.mkdir(parents=True, exist_ok=True)

    # FER2013 extracts to datasets/train and datasets/test.
    for split in ("train", "test"):
        source = RAW_DIR / split
        dest = target_dir / split
        if dest.exists():
            print(f"Skipping '{split}': already at {dest}")
        elif source.exists():
            print(f"Moving '{split}' -> {dest}")
            shutil.move(str(source), str(dest))
        else:
            print(f"Warning: neither {source} nor {dest} found.")


def organize_fatigue():
    print("\n--- Fatigue (DDD) ---")
    target_dir = PROCESSED_DIR / "fatigue"
    target_dir.mkdir(parents=True, exist_ok=True)

    source = RAW_DIR / "Driver Drowsiness Dataset (DDD)"
    if source.exists():
        print(f"Copying {source} -> {target_dir}")
        shutil.copytree(source, target_dir, dirs_exist_ok=True)

    # Some mirrors nest the class folders one level deeper.
    nested = target_dir / "Driver Drowsiness Dataset (DDD)"
    if nested.exists():
        print(f"Flattening {nested}")
        for item in nested.iterdir():
            shutil.move(str(item), str(target_dir))
        nested.rmdir()

    if (target_dir / "Drowsy").exists() and (target_dir / "Non Drowsy").exists():
        print("Fatigue data ready (Drowsy / Non Drowsy).")
    else:
        print(f"Warning: Drowsy / Non Drowsy folders not found under {target_dir}.")


def organize_pain():
    print("\n--- Pain proxy (CK+) ---")
    target_dir = PROCESSED_DIR / "pain"
    processed_dir = target_dir / "processed_proxy"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # CK+ may land either in datasets/ or already under data/pain/.
    search_roots = [RAW_DIR / "ckplus" / "CK+48", RAW_DIR / "CK+48",
                    RAW_DIR / "ckplus", target_dir]

    found = []
    for class_name in PAIN_PROXY_CLASSES:
        dest = processed_dir / class_name
        if dest.exists():
            print(f"Skipping '{class_name}': already at {dest}")
            found.append(class_name)
            continue

        source = next((root / class_name for root in search_roots
                       if (root / class_name).is_dir()), None)
        if source is None:
            print(f"Warning: class '{class_name}' not found in {[str(r) for r in search_roots]}")
            continue

        print(f"Copying {source} -> {dest}")
        shutil.copytree(source, dest)
        found.append(class_name)

    if found:
        print(f"Pain proxy ready in {processed_dir}: {found}")
    else:
        print("Warning: no pain proxy classes found.")


def main():
    print("Starting data preprocessing...")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    organize_emotion()
    organize_fatigue()
    organize_pain()

    print(f"\nDone. Data organised in: {PROCESSED_DIR.absolute()}")


if __name__ == "__main__":
    main()
