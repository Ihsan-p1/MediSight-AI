"""
Stage 3: one organised batch that produces every number in the docs/UPGRADE.md tables.

Run this once, unattended, on the machine with the GPU and the data. It is designed to
be an overnight job.

    py -3.10 -m scripts.run_sweep                  # everything
    py -3.10 -m scripts.run_sweep --stage ablations
    py -3.10 -m scripts.run_sweep --dry_run        # isolated rehearsal -> *_dryrun outputs

Ordering is deliberate: the cheap things that can invalidate everything run first.
  0. pipeline validation (dry runs)  -- if the subject split is broken, stop here
  1. baselines                       -- cheap, and they contextualise everything else
  2. ablations on a subsample        -- relative questions tolerate less data
  3. final full-data runs            -- the shipped models
  4. evaluation + calibration        -- per-class metrics, ECE, error grids
  5. crop sensitivity                -- needs a trained emotion checkpoint

Everything is resumable: completed steps are recorded in results/sweep_state.json and
skipped on a re-run. If the machine falls over at 3am you lose one step, not the night.
Use --force to re-run regardless.

At the end it writes docs/ABLATIONS.md -- markdown tables ready to paste into
docs/UPGRADE.md and docs/REPORT.md.
"""

# Runnable either way: `python -m scripts.run_sweep` (documented) or
# `python scripts/run_sweep.py` (habit). The second puts scripts/ on sys.path instead of
# the repository root, so `medisight` would not import without this.
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))


import argparse
import json
import os
import subprocess
import sys
import time

from medisight.paths import CHECKPOINTS_DIR, DOCS_DIR, RESULTS_DIR, ROOT  # noqa: E402
STATE_PATH = os.path.join(RESULTS_DIR, "sweep_state.json")
PY = sys.executable

DRYRUN_HOG_LIMIT = 200
DRYRUN_EAR_LIMIT = 50
DRYRUN_EVAL_LIMIT = 64

# Ablation grid from docs/UPGRADE.md 4.2. Emotion only -- it is the one task with enough
# data for these questions to have interesting answers.
ABLATIONS = [
    ("abl_A_noaug",   ["--model", "emotion", "--no_aug"]),
    ("abl_B_aug",     ["--model", "emotion"]),
    ("abl_C_aug_cw",  ["--model", "emotion", "--class_weights"]),
    ("abl_D_resnet",  ["--model", "emotion", "--class_weights", "--arch", "resnet18"]),
]


def tag_for(name, dry_run=False):
    return f"{name}_dryrun" if dry_run else name


def state_path_for(dry_run=False):
    if dry_run:
        return os.path.join(os.path.dirname(STATE_PATH), "sweep_state_dryrun.json")
    return STATE_PATH


def load_state(path=None):
    target = path or STATE_PATH
    if os.path.exists(target):
        with open(target) as f:
            return json.load(f)
    return {"done": {}}


def save_state(state, path=None):
    target = path or STATE_PATH
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "w") as f:
        json.dump(state, f, indent=2)


def run(step_name, cmd, state, force=False, allow_fail=False, depends_on=None,
        state_path=None):
    # Resume must key on the command, not just the step name: a --dry_run rehearsal
    # runs every step under the same names with --epochs 1, and keying on the name
    # alone let it mark the real sweep as already finished.
    #
    # Analysis steps need more than that - their command is identical either way,
    # but they read a checkpoint that retraining replaces. Rerun them whenever the
    # input is newer than the recorded run.
    prev = state["done"].get(step_name)
    if not force and prev:
        stale = None
        if prev.get("cmd") != cmd:
            stale = "config changed"
        elif depends_on and os.path.exists(depends_on):
            done_at = time.mktime(time.strptime(prev["when"], "%Y-%m-%d %H:%M:%S"))
            if os.path.getmtime(depends_on) > done_at:
                stale = f"{depends_on} is newer"
        if stale is None:
            print(f"[skip] {step_name} (done {prev['when']})")
            return True
        print(f"[rerun] {step_name}: {stale} since {prev['when']}")

    print(f"\n{'=' * 72}\n[run ] {step_name}\n       {' '.join(cmd)}\n{'=' * 72}")
    t0 = time.time()
    # cwd=ROOT so `-m scripts.train` resolves no matter where the sweep was launched
    # from. Every step also writes through medisight.paths, so its outputs land in the
    # repository's results/ rather than beside the caller.
    proc = subprocess.run([PY] + cmd, cwd=ROOT)
    dt = time.time() - t0

    if proc.returncode != 0:
        print(f"[FAIL] {step_name} exited {proc.returncode} after {dt:.0f}s")
        if not allow_fail:
            print("       Stopping. Fix it and re-run -- completed steps are skipped.")
        return False

    state["done"][step_name] = {"when": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "seconds": round(dt, 1), "cmd": cmd}
    save_state(state, state_path)
    print(f"[ok  ] {step_name} in {dt:.0f}s")
    return True


# =============================================================
# Stages
# =============================================================

def stage_validate(a, state):
    """Stage 0. Blocking: nothing downstream is trustworthy if this is wrong."""
    ok = True
    sp = state_path_for(a.dry_run)
    # Cheapest first, so a broken pipeline surfaces in seconds rather than minutes.
    for task in sorted(a.tasks, key=lambda t: {"pain": 0, "fatigue": 1}.get(t, 2)):
        ok &= run(f"dryrun_{task}",
                  ["-m", "scripts.train", "--model", task, "--dry_run",
                   "--workers", str(a.workers), "--data_root", a.data_root],
                  state, a.force, state_path=sp)
    if not ok:
        return False

    # Re-read what the dry runs recorded about the split.
    dirty = []
    missing = []
    for task in ("pain", "fatigue"):
        if task not in a.tasks:
            continue
        p = os.path.join(RESULTS_DIR, f"{task}_dryrun.json")
        if not os.path.exists(p):
            missing.append(task)
            continue
        with open(p) as f:
            if not json.load(f).get("split_is_clean", True):
                dirty.append(task)
    if missing:
        print("\n" + "!" * 72)
        print(f"!!! Missing dry-run validation output for: {', '.join(missing)}")
        print("!!! Re-run with --force so Stage 0 writes fresh *_dryrun.json files.")
        print("!" * 72)
        return False
    if dirty:
        print("\n" + "!" * 72)
        print(f"!!! Subject parsing FAILED for: {', '.join(dirty)}")
        print("!!! Every number produced from here would be leaked.")
        print("!!! Fix subject_of() in medisight/dataset_loader.py, then re-run.")
        print("!" * 72)
        return False
    return True


def stage_baselines(a, state):
    ok = True
    sp = state_path_for(a.dry_run)
    for task in a.tasks:
        cmd = ["-m", "medisight.baselines", "--model", task, "--data_root", a.data_root,
               "--workers", str(a.workers),
               "--resnet_epochs", str(a.resnet_epochs)]
        if a.dry_run:
            cmd += ["--tag", tag_for(task, True),
                    "--hog_limit", str(DRYRUN_HOG_LIMIT),
                    "--ear_limit", str(DRYRUN_EAR_LIMIT)]
        ok &= run(f"baselines_{task}", cmd, state, a.force, allow_fail=True,
                  state_path=sp)
    return ok


def stage_ablations(a, state):
    ok = True
    sp = state_path_for(a.dry_run)
    for tag, extra in ABLATIONS:
        out_tag = tag_for(tag, a.dry_run)
        train_cmd = ["-m", "scripts.train", "--tag", tag,
                     "--epochs", str(a.ablation_epochs),
                     "--subsample", str(a.subsample), "--workers", str(a.workers),
                     "--data_root", a.data_root] + extra
        if a.dry_run:
            train_cmd.append("--dry_run")
        ok &= run(tag, train_cmd, state, a.force, allow_fail=True, state_path=sp)
        # Accuracy alone cannot answer what the class-weighting row is for: the
        # point of weighting is minority recall, and a model that never predicts
        # disgust can still post a decent accuracy. Score each ablation per class.
        ckpt = os.path.join(CHECKPOINTS_DIR, f"{out_tag}_best.pth")
        arch = extra[extra.index("--arch") + 1] if "--arch" in extra else "custom"
        ok &= run(f"eval_{tag}",
                  ["-m", "medisight.evaluate", "--model", "emotion", "--checkpoint", ckpt,
                   "--tag", out_tag, "--arch", arch, "--data_root", a.data_root,
                   "--workers", str(a.workers)],
                  state, a.force, allow_fail=True, depends_on=ckpt, state_path=sp)
    return ok


# Class weighting is applied per task, not blanket, because it is only a win where
# the imbalance is severe enough to pay for the precision it costs.
#   emotion: measured at 15 epochs on the full set, weighting LOSES on every axis
#            that matters -- accuracy .6344 -> .6098, macro-F1 .6014 -> .5675, and
#            even disgust F1 .539 -> .446 (recall .47 -> .80 but precision .63 -> .31).
#   fatigue: 3558/2971 is a 1.20:1 split, so weights would be near-identity anyway.
#   pain:    42/27/9 is 4.7:1 on a 78-image test set. Kept on, but note that the
#            split is too small to measure the trade-off the way emotion's was.
CLASS_WEIGHTED = {"emotion": False, "fatigue": False, "pain": True}


def stage_final(a, state):
    ok = True
    sp = state_path_for(a.dry_run)
    for task in a.tasks:
        cmd = ["-m", "scripts.train", "--model", task, "--epochs", str(a.epochs),
               "--workers", str(a.workers), "--data_root", a.data_root]
        if CLASS_WEIGHTED.get(task):
            cmd.append("--class_weights")
        if a.dry_run:
            cmd.append("--dry_run")
        ok &= run(f"final_{task}", cmd, state, a.force, allow_fail=True,
                  state_path=sp)
    if a.multitask:
        mt_cmd = ["-m", "scripts.train", "--multitask", "--epochs", str(a.epochs),
                  "--workers", str(a.workers), "--data_root", a.data_root]
        if a.dry_run:
            mt_cmd.append("--dry_run")
        ok &= run("final_multitask", mt_cmd, state, a.force, allow_fail=True,
                  state_path=sp)
    return ok


def stage_analysis(a, state):
    ok = True
    sp = state_path_for(a.dry_run)
    for task in a.tasks:
        out_tag = tag_for(task, a.dry_run)
        ckpt = os.path.join(CHECKPOINTS_DIR, f"{out_tag}_best.pth")
        ev_cmd = ["-m", "medisight.evaluate", "--model", task, "--robustness",
                  "--data_root", a.data_root, "--workers", str(a.workers)]
        cal_cmd = ["-m", "scripts.calibrate", "--model", task,
                   "--data_root", a.data_root, "--workers", str(a.workers)]
        if a.dry_run:
            ev_cmd += ["--tag", out_tag, "--checkpoint", ckpt,
                       "--robustness_limit", str(DRYRUN_EVAL_LIMIT)]
            cal_cmd += ["--tag", out_tag, "--checkpoint", ckpt]
        ok &= run(f"eval_{task}", ev_cmd, state, a.force, allow_fail=True,
                  depends_on=ckpt, state_path=sp)
        ok &= run(f"calib_{task}", cal_cmd, state, a.force, allow_fail=True,
                  depends_on=ckpt, state_path=sp)
    mt_tag = tag_for("multitask", a.dry_run)
    mt = os.path.join(CHECKPOINTS_DIR, f"{mt_tag}_best.pth")
    if a.multitask and os.path.exists(mt):
        for task in a.tasks:
            mt_ev_cmd = ["-m", "medisight.evaluate", "--model", task, "--multitask",
                         "--data_root", a.data_root, "--workers", str(a.workers)]
            if a.dry_run:
                mt_ev_cmd += ["--tag", f"{mt_tag}_{task}", "--checkpoint", mt]
            ok &= run(f"eval_multitask_{task}", mt_ev_cmd, state, a.force,
                      allow_fail=True, depends_on=mt, state_path=sp)
    return ok


def stage_crop(a, state):
    sp = state_path_for(a.dry_run)
    out_tag = tag_for("emotion", a.dry_run)
    ckpt = os.path.join(CHECKPOINTS_DIR, f"{out_tag}_best.pth")
    cmd = ["-m", "experiments.crop_sensitivity", "--model", "emotion",
           "--data_root", a.data_root, "--workers", str(a.workers)]
    if a.dry_run:
        cmd += ["--tag", out_tag, "--checkpoint", ckpt,
                "--limit", str(DRYRUN_EVAL_LIMIT)]
    return run("crop_sensitivity", cmd, state, a.force, allow_fail=True,
               depends_on=ckpt, state_path=sp)


# =============================================================
# Report
# =============================================================

def _load(name):
    p = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def _cell(v, fmt="{:.4f}"):
    return fmt.format(v) if isinstance(v, (int, float)) else "_pending_"


def write_report(a):
    """Assemble results/*.json into markdown tables matching docs/UPGRADE.md section 4."""
    dry = bool(getattr(a, "dry_run", False))
    out = ["# Sweep results", "",
           f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}.",
           f"Ablation subsample fraction: **{a.subsample:.0%}** of the train split "
           "(val and test at full size).", ""]

    rehearsal = [t for t in a.tasks
                 if ((_load(f"{tag_for(t, dry)}.json") or {}).get("config") or {}).get("epochs") == 1]
    if dry or rehearsal:
        detail = (f"Trained for 1 epoch: {', '.join(rehearsal)}. "
                  if rehearsal else "Dry-run rehearsal output. ")
        out += ["> **REHEARSAL OUTPUT -- DO NOT PUBLISH.** "
                f"{detail}"
                "These numbers are plumbing checks, not results. "
                "Re-run without `--dry_run` to produce publishable tables.", ""]

    # -- baselines
    out += ["## Baselines", "",
            "| Task | Majority | HOG+LinearSVC | ResNet18 | EAR | Ours |",
            "|------|----------|---------------|----------|-----|------|"]
    for task in a.tasks:
        t_tag = tag_for(task, dry)
        b = _load(f"{t_tag}_baselines.json") or {}
        bl = b.get("baselines", {})
        ours = _load(f"{t_tag}.json") or {}

        def g(k):
            v = bl.get(k, {})
            return _cell(v.get("accuracy")) if "accuracy" in v else "_pending_"

        out.append(f"| {task} | {g('majority')} | {g('hog_svm')} | {g('resnet18')} "
                   f"| {g('ear') if task == 'fatigue' else 'n/a'} "
                   f"| {_cell(ours.get('test_acc'))} |")
    out.append("")

    # The "Ours" column above is a single run. Whether any lead in it is a result or a
    # lucky seed is not answerable from this table, so say so and point at the spread.
    sv = None if dry else _load("seed_variance.json")
    if sv:
        out += ["The `Ours` column is one seed. Across seeds:", "",
                "| Task | Test accuracy | Macro-F1 | Shipped checkpoint |",
                "|------|---------------|----------|--------------------|"]
        for task in a.tasks:
            s = sv.get(task)
            if not s:
                continue
            shipped = ""
            if "shipped_z" in s:
                shipped = (f"{s['shipped_test_acc']:.4f} "
                           f"({s['shipped_z']:+.2f} sd, seed {s['shipped_seed']})")
            out.append(f"| {task} "
                       f"| {s['test_acc']['mean']:.4f} +/- {s['test_acc']['std']:.4f} "
                       f"| {s['macro_f1']['mean']:.4f} +/- {s['macro_f1']['std']:.4f} "
                       f"| {shipped} |")
        out += ["", "Run `python -m experiments.seed_variance` for the per-seed detail "
                "and for which baseline leads fail to clear the spread.", ""]
    else:
        out += ["The `Ours` column is a single seed, so it cannot say whether a lead is "
                "a result or a lucky draw. Run `python -m experiments.seed_variance` "
                "after retraining at several seeds.", ""]

    # -- ablations
    out += ["## Ablations (emotion)", "",
            "| Run | Aug | Weights | Backbone | Val acc | Test acc | Macro-F1 | Disgust recall |",
            "|-----|-----|---------|----------|---------|----------|----------|----------------|"]
    spec = {"abl_A_noaug": ("off", "off", "EmotionNet"),
            "abl_B_aug": ("on", "off", "EmotionNet"),
            "abl_C_aug_cw": ("on", "on", "EmotionNet"),
            "abl_D_resnet": ("on", "on", "ResNet18")}
    for tag, (aug, cw, arch) in spec.items():
        a_tag = tag_for(tag, dry)
        r = _load(f"{a_tag}.json") or {}
        ev = _load(f"{a_tag}_eval.json") or {}
        f1 = _cell(ev.get("macro", {}).get("f1"))
        dis = _cell(ev.get("per_class", {}).get("disgust", {}).get("recall"))
        out.append(f"| {tag[4]} | {aug} | {cw} | {arch} "
                   f"| {_cell(r.get('best_val_acc'))} | {_cell(r.get('test_acc'))} "
                   f"| {f1} | {dis} |")
    out.append("")

    # -- multitask
    mt = _load(f"{tag_for('multitask', dry)}.json")
    out += ["## Multi-task vs separate", "",
            "| Task | Separate | MultiTaskNet | Delta |",
            "|------|----------|--------------|-------|"]
    for task in a.tasks:
        sep = (_load(f"{tag_for(task, dry)}.json") or {}).get("test_acc")
        joint = (mt or {}).get("test_acc_per_task", {}).get(task)
        delta = (joint - sep) if isinstance(sep, float) and isinstance(joint, float) else None
        out.append(f"| {task} | {_cell(sep)} | {_cell(joint)} | "
                   f"{_cell(delta, '{:+.4f}')} |")
    out.append("")

    # -- calibration
    out += ["## Calibration", "",
            "| Model | ECE before | ECE after | T | Acc unchanged |",
            "|-------|-----------|-----------|---|---------------|"]
    for task in a.tasks:
        c = _load(f"{tag_for(task, dry)}_calibration.json") or {}
        same = ("yes" if abs(c.get("accuracy_before", 0) -
                             c.get("accuracy_after", 0)) < 1e-9 else "NO -- bug")
        out.append(f"| {task} | {_cell(c.get('ece_before'))} "
                   f"| {_cell(c.get('ece_after'))} | {_cell(c.get('temperature'), '{:.3f}')} "
                   f"| {same if c else '_pending_'} |")
    out.append("")

    # -- crop
    cs = _load(f"{tag_for('emotion', dry)}_crop_sensitivity.json")
    out += ["## Crop-padding sensitivity", ""]
    if cs:
        out += ["| Padding | Accuracy |", "|---------|----------|"]
        out += [f"| {r['padding']:+g} | {r['accuracy']:.4f} |" for r in cs["curve"]]
        # Do not report the argmax as a recommendation. It sits at 0 by
        # construction -- 0 means the test image is untouched, and FER2013 test
        # crops already carry the tightness the model trained on. What transfers
        # is the decay rate on each side, which says which way is cheaper to be
        # wrong at inference time.
        peak = max(r["accuracy"] for r in cs["curve"])
        rate = {}
        for side, sel in (("too tight", lambda p: p < 0), ("too loose", lambda p: p > 0)):
            drops = [(peak - r["accuracy"]) / abs(r["padding"])
                     for r in cs["curve"] if sel(r["padding"])]
            if drops:
                rate[side] = max(drops)
        out += ["", "Accuracy lost per 1.0 of crop mismatch: "
                    + ", ".join(f"**{k}** {v:.3f}" for k, v in rate.items()) + ".",
                "", "The peak at +0 is an artifact of the method, not a "
                    "recommendation: 0 means the test image is unmodified, and "
                    "FER2013 crops already match training tightness. This curve "
                    "does not name a `get_face_roi` padding -- it only says which "
                    "direction of error is cheaper.", ""]
    else:
        out += ["_pending_", ""]

    # -- robustness
    out += ["## Robustness", "", "| Perturbation | " +
            " | ".join(a.tasks) + " |", "|---|" + "---|" * len(a.tasks)]
    evs = {t: _load(f"{tag_for(t, dry)}_eval.json") or {} for t in a.tasks}
    names = []
    for t in a.tasks:
        names = list((evs[t].get("robustness") or {}).get("perturbed", {}).keys()) or names
    for n in names:
        cells = []
        for t in a.tasks:
            d = (evs[t].get("robustness") or {}).get("perturbed", {}).get(n, {})
            cells.append(_cell(d.get("delta"), "{:+.4f}"))
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    if not names:
        out.append("| _pending_ |" + " _pending_ |" * len(a.tasks))
    out.append("")

    # -- integrity
    out += ["## Split integrity", ""]
    for task in a.tasks:
        r = _load(f"{tag_for(task, dry)}.json") or {}
        c = r.get("split_is_clean")
        if c is None:
            how = "_pending_"
        elif c is False:
            how = "RANDOM SPLIT -- LEAKED"
        elif task == "emotion":
            # FER2013 ships no subject ids, so subject-disjointness cannot be
            # checked at all. Calling it "subject-disjoint" would claim a
            # guarantee nobody verified. The official partition is the strongest
            # honest statement available.
            how = ("official FER2013 train/test partition; no subject ids exist, "
                   "so subject overlap is unverifiable")
        else:
            how = "subject-disjoint"
        out.append(f"- **{task}**: {how}")
    out.append("")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    if dry:
        path = os.path.join(RESULTS_DIR, "ABLATIONS_dryrun.md")
    else:
        os.makedirs(DOCS_DIR, exist_ok=True)
        path = os.path.join(DOCS_DIR, "ABLATIONS.md")
    with open(path, "w") as f:
        f.write("\n".join(out))
    print(f"\nTables -> {path}")
    if not dry:
        print("Paste these into docs/UPGRADE.md section 4 and docs/REPORT.md.")


# =============================================================

def main():
    ap = argparse.ArgumentParser(description="MediSight-AI Stage 3 sweep")
    ap.add_argument("--stage", default="all",
                    choices=["all", "validate", "baselines", "ablations", "final",
                             "analysis", "crop", "report"])
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--tasks", default="emotion,fatigue,pain")
    ap.add_argument("--epochs", type=int, default=15, help="Final full-data runs")
    ap.add_argument("--ablation_epochs", type=int, default=8)
    ap.add_argument("--resnet_epochs", type=int, default=5)
    ap.add_argument("--subsample", type=float, default=0.3,
                    help="Train-split fraction for ablations")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--multitask", action="store_true", default=True)
    ap.add_argument("--no_multitask", dest="multitask", action="store_false")
    ap.add_argument("--force", action="store_true", help="Re-run completed steps")
    ap.add_argument("--skip_validate", action="store_true",
                    help="Skip stage 0. Only if you have already seen it pass.")
    ap.add_argument("--dry_run", action="store_true",
                    help="Tiny end-to-end rehearsal of the whole sweep")
    a = ap.parse_args()

    a.tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]

    if a.dry_run:
        a.epochs = a.ablation_epochs = a.resnet_epochs = 1
        a.subsample = 0.02
        a.force = True
        print("DRY RUN: 1 epoch (2% train subsample for CNN stages; baselines still "
              "evaluate full test sets), isolated to *_dryrun outputs. Numbers are noise.\n")

    state = load_state(state_path_for(a.dry_run))
    t0 = time.time()

    stages = {"validate": stage_validate, "baselines": stage_baselines,
              "ablations": stage_ablations, "final": stage_final,
              "analysis": stage_analysis, "crop": stage_crop}

    if a.stage == "report":
        write_report(a)
        return

    order = (["validate", "baselines", "ablations", "final", "analysis", "crop"]
             if a.stage == "all" else [a.stage])

    for name in order:
        if name == "validate" and a.skip_validate:
            print("[skip] validate (--skip_validate)")
            continue
        if not stages[name](a, state) and name == "validate":
            # Only stage 0 is fatal -- a failed baseline should not cost you the night.
            print("\nStage 0 failed. Nothing downstream would be trustworthy. Stopping.")
            write_report(a)
            return

    write_report(a)
    print(f"\nSweep finished in {(time.time() - t0) / 60:.1f} min.")
    if not a.dry_run:
        print("Remaining by hand: fill docs/UPGRADE.md section 4 and the README/REPORT tables.")


if __name__ == "__main__":
    main()
