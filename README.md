# MediSight-AI

MediSight-AI is a webcam pipeline for facial analysis: emotion, drowsiness, and a three-class pain proxy.

The first version reported 99.97% drowsiness accuracy (and 100% on the pain proxy) because a random split over video frames put near-duplicate frames of the same person in both train and test. Tested by person across all 28 drivers, the drowsiness CNN drops to **56.6%**, barely above always guessing "drowsy" (**53.5%**). Measuring how open the eyes are with Eye Aspect Ratio (EAR) reaches **68.3%** using one fixed threshold (`0.21`, no fitting) and **75.6%** when it reads all of a driver's unlabelled frames offline with a ratio fitted on the other drivers.

```mermaid
flowchart LR
    F[Webcam frame] --> D[MediaPipe FaceDetection<br/>face crop]
    F --> M[MediaPipe FaceMesh<br/>478 landmarks]
    D --> E[EmotionNet<br/>7 emotions]
    D --> P[PainNet<br/>CK+ 3-class proxy]
    D --> C[DrowsinessNet<br/>CNN baseline]
    M --> G[EAR + PERCLOS<br/>drowsiness, eye openness]
```

The eye-geometry track ([`medisight/perclos.py`](medisight/perclos.py)) scored higher than `DrowsinessNet` on single frames, and adds PERCLOS (percentage of eye closure over a 30-second window) because a single frame cannot tell a blink from falling asleep. `DrowsinessNet` stays in the repo as the baseline it beat.

## Eye geometry beats the drowsiness CNN on 20 of 28 drivers

All 28 people in the Driver Drowsiness Dataset (DDD) were split into seven groups of four so every driver is tested once. Each round trained `DrowsinessNet` on 20 people, picked its epoch on 4, and tested on the remaining 4 ([`experiments/person_folds.py`](experiments/person_folds.py)). EAR was scored on the same 41,793 frames without reading any label of the driver being tested ([`experiments/ear_by_person.py`](experiments/ear_by_person.py)):

| Method | Accuracy (41,793 frames) | Macro-F1 | Mean over people (95% CI) |
|---|---|---|---|
| EAR, per-person offline baseline | **0.7556** | **0.7556** | 0.742 (0.676 to 0.804) |
| EAR, fixed threshold (0.21) | 0.6827 | 0.6735 | 0.692 (0.618 to 0.762) |
| `DrowsinessNet`, 7 trainings | 0.5655 | 0.5584 | 0.575 (0.506 to 0.647) |
| Always "drowsy" | 0.5347 | 0.3484 | 0.551 (0.483 to 0.622) |

On accuracy, `DrowsinessNet` cannot be separated from always answering "drowsy" (lead of 0.024 per person, 95% CI -0.076 to 0.125), and it scores below 50% on 11 of 28 drivers against 3 of 28 for per-person EAR. Each EAR method beats the CNN on 20 of 28 drivers (17 drivers for both together). Repeating the old random split with today's code still gives 0.9998; in the underlying Real-Life Drowsiness Dataset, participants labelled each whole video themselves ([arXiv 1904.07312](https://arxiv.org/abs/1904.07312)), so recognising the video is enough to get the label right. Intervals resample the 28 people rather than frames, treat people as independent despite shared fold models, and do not include training seed variance.

## Emotion beats its baselines, while classical HOG beats the pain proxy CNN

Test accuracy across four random seeds on the official FER2013 split and subject-disjoint Extended Cohn-Kanade (CK+) split (baselines are single runs):

| Task (test images) | Majority | HOG + LinearSVC | ResNet18 | Custom CNN (4-seed mean) |
|---|---|---|---|---|
| Emotion, FER2013 (7,178) | 0.2471 | 0.3709 | 0.5841 | **0.6328 ± 0.0027** (macro-F1 0.5953) |
| Pain proxy, CK+ (78) | 0.5385 | **0.9872** | 0.8974 | 0.8974 ± 0.0377 (macro-F1 0.8255) |

On 354 CK+ training images, classical HOG features with a linear SVM (HOG + LinearSVC) reach 0.9784 macro-F1, 15 points ahead of `PainNet`. With only 78 test images, `PainNet`'s 95% sampling interval is ±0.0683 (0.8105 to 0.9471), wider than its ±0.0377 seed spread. An optional shared-backbone `MultiTaskNet` cuts parameters from 5.89 M to 2.72 M and gains +0.0769 on pain, but drops accuracy on emotion (-0.0592) and fatigue (-0.3083), so the separate models stay default. Full metrics, calibration, ablations and seed spread are in [`docs/REPORT.md`](docs/REPORT.md) and [`docs/ABLATIONS.md`](docs/ABLATIONS.md).

## Where this system falls short

- The 0.7556 per-person EAR score reads all unlabelled frames of a driver offline (which a live camera cannot do) and still falls below 50% on 3 of 28 drivers, including two with only drowsy frames (0.30 and 0.44).
- Live auto-calibration takes the 75th percentile of the first 60 detected face frames without checking whether the eyes are open, so the user must keep their eyes open at startup. Neither that 60-frame window nor the 30-second PERCLOS metric has been scored on continuous video.
- `DrowsinessNet` loses 20.7 accuracy points under 30% dimming (against 1.4 points for `EmotionNet`), which directly hits night-driving conditions.
- Pain is a posed proxy (CK+ disgust, sadness and surprise) because the clinical UNBC-McMaster pain dataset requires a data agreement. This is not a pain detector.
- Full pipeline throughput is 15.3 FPS (65.4 ms mean, 79.1 ms p95) at 1280×720 on an RTX 3050 Laptop GPU, down from 51.2 FPS for face detection alone.
- FER2013 and CK+ carry no demographic metadata, so fairness cannot be measured. FER2013 also ships no subject IDs, so person overlap cannot be ruled out, and human annotator agreement is roughly 65%. Full limits are in [`docs/REPORT.md`](docs/REPORT.md) §5 and [`docs/UPGRADE.md`](docs/UPGRADE.md).

## Run it

Use a dedicated Python 3.10 virtual environment. MediaPipe 0.10.21 requires `protobuf<5`, which conflicts with TensorFlow 2.20+ at import time if both share one environment.

```bash
git clone https://github.com/Ihsan-p1/MediSight-AI.git
cd MediSight-AI

python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m unittest discover tests
python -c "from medisight.face_detector import FaceDetector; FaceDetector(); print('mediapipe OK')"
```

The 93 unit tests need no dataset, GPU or checkpoints. [SETUP.md](SETUP.md) covers CUDA 12.4 install, dependency constraints, dataset downloads, training, reproducing the 28-driver and 4-seed evaluations, webcam controls, the Python API and repository layout.

## Licence

Code is [MIT](LICENSE). Datasets (FER2013, DDD, CK+) are not bundled and keep their own licences; CK+ requires registration and is for non-commercial research only. Checkpoints are not committed to git and are not covered by MIT, as trained weights carry their dataset's licence.
