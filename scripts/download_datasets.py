"""
Download the three Kaggle datasets MediSight-AI actually trains on.

Requires a Kaggle API token at ~/.kaggle/kaggle.json.

Face detection and landmarks are handled by MediaPipe's pretrained graphs, so
no face/landmark dataset is needed - earlier versions downloaded WIDER FACE and
LaPa (several GB) and never trained on either.
"""

# Runnable either way: `python -m scripts.download_datasets` (documented) or
# `python scripts/download_datasets.py` (habit). The second puts scripts/ on sys.path instead of
# the repository root, so `medisight` would not import without this.
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))


import os

# Kaggle slug -> the folder or file name it extracts to, used to skip re-downloads.
DATASETS = {
    # Emotion: FER2013. Standard 7-class benchmark, ships its own train/test split.
    "msambare/fer2013": "train",
    # Fatigue: Driver Drowsiness Dataset (DDD).
    "ismailnasri20/driver-drowsiness-dataset-ddd": "Driver Drowsiness Dataset (DDD)",
    # Pain proxy: CK+. UNBC-McMaster (real pain) requires a manual access
    # agreement, so we use CK+ expressions that share Action Units with pain.
    "shawon10/ckplus": "ckplus",
}


def download_kaggle(api, dataset, extract_name, out_dir="datasets"):
    os.makedirs(out_dir, exist_ok=True)

    target = os.path.join(out_dir, extract_name)
    archive = os.path.join(out_dir, dataset.split("/")[-1] + ".zip")
    if os.path.exists(target) or os.path.exists(archive):
        print(f"Skipping {dataset}: already present at {target}")
        return

    print(f"Downloading {dataset}...")
    try:
        api.dataset_download_files(dataset, path=out_dir, unzip=True)
    except Exception as exc:
        # One bad slug must not abort the datasets that would still download.
        print(f"FAILED: {dataset} ({exc})")
        return
    print(f"Downloaded: {dataset}")


def main():
    # The Python API is used instead of the 'kaggle' console script: pip's
    # launcher .exe hardcodes the interpreter it was installed against, so a
    # kaggle installed under a different Python breaks with "Unable to create
    # process". Importing the package always runs in the active interpreter.
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("Error: 'kaggle' not installed. Run 'pip install kaggle'.")
        return

    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as exc:
        print(f"Error: Kaggle authentication failed ({exc}). "
              "Place your API token at ~/.kaggle/kaggle.json")
        return

    print("Starting MediSight-AI dataset download...")
    for dataset, extract_name in DATASETS.items():
        download_kaggle(api, dataset, extract_name)

    print("\nDone. Next: python -m scripts.preprocess_data")


if __name__ == "__main__":
    main()
