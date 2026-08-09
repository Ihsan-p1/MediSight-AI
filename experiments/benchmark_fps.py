"""
Measure end-to-end throughput of MediSightAI.process_frame.

Why re-measure
--------------
The README carried "~50 FPS on an RTX 3050" from before the pipeline changed. Since
then PERCLOS added a full face-mesh pass and the BGR fix added a colour conversion per
crop, so the old figure describes code that no longer exists. It was the one claim in
the README that had never been re-checked.

Method
------
A real face image is upscaled to the demo's capture resolution and fed through
`process_frame` in a loop. Timing the same frame repeatedly isolates compute cost from
camera I/O, which is the right thing to isolate: `cv2.VideoCapture` blocks on the
sensor, so a webcam loop measures the camera's frame rate, not the model's.

Read the number accordingly. It is the ceiling the pipeline allows, not the frame rate
a user will observe -- a 30 FPS webcam caps the demo at 30 no matter what this prints.

The per-stage breakdown comes from toggling components off, so each row is
"throughput with this enabled" against the all-off floor, not an independent profile.
"""

import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medisight.medisight_ai import MediSightAI                  # noqa: E402

from medisight.paths import RESULTS_DIR  # noqa: E402


def load_face(data_root, width, height, face_fraction=0.6):
    """
    A real face at capture resolution. A synthetic frame would fail detection.

    The dataset crops are roughly square, so they are letterboxed onto the 16:9 canvas
    rather than stretched. Stretching a square crop to 1280x720 distorts the face enough
    that MediaPipe stops finding it -- which would have benchmarked the detector's
    failure path instead of the pipeline.
    """
    for pattern in ("fatigue/Non Drowsy/*.png", "fatigue/Drowsy/*.png",
                    "fatigue/*/*.png"):
        hits = sorted(glob.glob(os.path.join(data_root, pattern)))
        if not hits:
            continue
        img = cv2.imread(hits[0])
        if img is None:
            continue
        scale = (height * face_fraction) / img.shape[0]
        face = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))
        canvas = np.full((height, width, 3), 90, dtype=np.uint8)
        y = (height - face.shape[0]) // 2
        x = (width - face.shape[1]) // 2
        canvas[y:y + face.shape[0], x:x + face.shape[1]] = face
        return canvas, hits[0]
    return None, None


def bench(medisight, frame, iters, warmup, **flags):
    for _ in range(warmup):
        medisight.process_frame(frame, **flags)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        medisight.process_frame(frame, **flags)
        times.append(time.perf_counter() - t0)
    times = np.array(times) * 1000.0                   # ms
    return {"fps": float(1000.0 / times.mean()),
            "ms_mean": float(times.mean()),
            "ms_p50": float(np.percentile(times, 50)),
            "ms_p95": float(np.percentile(times, 95))}


def main():
    ap = argparse.ArgumentParser(description="Throughput benchmark for process_frame")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args()

    frame, src = load_face(args.data_root, args.width, args.height)
    if frame is None:
        print(f"No face image found under {args.data_root}/fatigue. "
              "Run scripts/download_datasets.py and scripts/preprocess_data.py first.")
        return 1

    import torch
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable, falling back to CPU.")
        device = "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    medisight = MediSightAI(device=device)

    # A frame with no detected face skips every model, so the number would be a lie.
    probe = medisight.process_frame(frame)
    if not probe["face_detected"]:
        print(f"MediaPipe found no face in {src} at {args.width}x{args.height}. "
              "Benchmarking this frame would time the detector's failure path.")
        return 1

    configs = [
        ("full pipeline", {}),
        ("no perclos", {"enable_perclos": False, "enable_landmarks": False}),
        ("emotion only", {"enable_fatigue": False, "enable_pain": False,
                          "enable_perclos": False, "enable_landmarks": False}),
        ("detection only", {"enable_emotion": False, "enable_fatigue": False,
                            "enable_pain": False, "enable_perclos": False,
                            "enable_landmarks": False}),
    ]

    print(f"\ndevice: {gpu}   frame: {args.width}x{args.height} from {src}")
    print(f"iters: {args.iters} (+{args.warmup} warmup)\n")
    print(f"{'configuration':<18}{'FPS':>9}{'mean ms':>10}{'p50':>8}{'p95':>8}")
    out = {}
    for name, flags in configs:
        r = bench(medisight, frame, args.iters, args.warmup, **flags)
        out[name] = r
        print(f"{name:<18}{r['fps']:>9.1f}{r['ms_mean']:>10.2f}"
              f"{r['ms_p50']:>8.2f}{r['ms_p95']:>8.2f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "fps_benchmark.json")
    with open(path, "w") as f:
        json.dump({"device": gpu, "torch": torch.__version__,
                   "resolution": [args.width, args.height], "source_frame": src,
                   "iters": args.iters, "configs": out}, f, indent=2)
    print(f"\nWrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
