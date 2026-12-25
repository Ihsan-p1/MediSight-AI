"""Tests that scripts/run_sweep.py --dry_run never overwrites real outputs."""

import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

from scripts import run_sweep


def _make_args(**overrides):
    defaults = dict(
        tasks=["emotion", "fatigue", "pain"],
        data_root="data",
        epochs=15,
        ablation_epochs=8,
        resnet_epochs=5,
        subsample=0.3,
        workers=0,
        multitask=True,
        force=False,
        skip_validate=False,
        dry_run=False,
    )
    defaults.update(overrides)
    return types.SimpleNamespace(**defaults)


class TestRunSweepDryRunIsolation(unittest.TestCase):
    """Dry-run rehearsals must isolate state, checkpoints, results and reports."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.results_dir = os.path.join(self.tmp, "results")
        self.docs_dir = os.path.join(self.tmp, "docs")
        self.ckpt_dir = os.path.join(self.tmp, "checkpoints")
        os.makedirs(self.results_dir)
        os.makedirs(self.docs_dir)
        os.makedirs(self.ckpt_dir)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_state_path_for_dry_run_is_separate_from_real_state(self):
        real_path = run_sweep.state_path_for(False)
        dry_path = run_sweep.state_path_for(True)
        self.assertEqual(real_path, run_sweep.STATE_PATH)
        self.assertNotEqual(dry_path, real_path)
        self.assertIn("dryrun", os.path.basename(dry_path))

    def test_stage_validate_checks_dryrun_json_not_old_real_json(self):
        # Old real run says clean, while the fresh dry-run caught a leaked split.
        with open(os.path.join(self.results_dir, "pain.json"), "w") as f:
            json.dump({"split_is_clean": True}, f)
        with open(os.path.join(self.results_dir, "pain_dryrun.json"), "w") as f:
            json.dump({"split_is_clean": False}, f)

        args = _make_args(tasks=["pain"], dry_run=False)
        with mock.patch.object(run_sweep, "RESULTS_DIR", self.results_dir), \
             mock.patch.object(run_sweep, "run", return_value=True):
            ok = run_sweep.stage_validate(args, {"done": {}})
        self.assertFalse(ok, "stage_validate must inspect pain_dryrun.json, not pain.json")

    def test_stage_validate_fails_when_dryrun_json_is_missing(self):
        args = _make_args(tasks=["pain"], dry_run=False)
        with mock.patch.object(run_sweep, "RESULTS_DIR", self.results_dir), \
             mock.patch.object(run_sweep, "run", return_value=True):
            ok = run_sweep.stage_validate(args, {"done": {}})
        self.assertFalse(ok, "stage_validate must not pass when pain_dryrun.json is absent")

    def test_dry_run_stages_use_dryrun_tags_checkpoints_state_and_caps(self):
        calls = []

        def fake_run(step_name, cmd, state, force=False, allow_fail=False,
                     depends_on=None, state_path=None):
            calls.append((step_name, cmd, depends_on, state_path))
            return True

        # Seed dry-run multitask checkpoint so multitask eval commands get issued too.
        open(os.path.join(self.ckpt_dir, "multitask_dryrun_best.pth"), "w").close()

        args = _make_args(tasks=["emotion", "fatigue"], epochs=1,
                          ablation_epochs=1, resnet_epochs=1,
                          subsample=0.02, force=True, dry_run=True)
        state = {"done": {}}
        expected_state_path = run_sweep.state_path_for(True)

        with mock.patch.object(run_sweep, "CHECKPOINTS_DIR", self.ckpt_dir), \
             mock.patch.object(run_sweep, "run", side_effect=fake_run):
            run_sweep.stage_baselines(args, state)
            run_sweep.stage_ablations(args, state)
            run_sweep.stage_final(args, state)
            run_sweep.stage_analysis(args, state)
            run_sweep.stage_crop(args, state)

        # Every step must write to the dry-run state file, never the real one.
        self.assertTrue(calls)
        for name, _, _, sp in calls:
            self.assertEqual(sp, expected_state_path, msg=f"step {name} used wrong state_path")

        by_step = {name: (cmd, dep) for name, cmd, dep, _ in calls}

        # Baselines: tagged _dryrun and capped so HOG/EAR stay fast.
        for task in ("emotion", "fatigue"):
            cmd, _ = by_step[f"baselines_{task}"]
            self.assertIn("--tag", cmd)
            self.assertEqual(cmd[cmd.index("--tag") + 1], f"{task}_dryrun")
            self.assertIn("--hog_limit", cmd)
            self.assertLessEqual(int(cmd[cmd.index("--hog_limit") + 1]), 200)
            self.assertIn("--ear_limit", cmd)
            self.assertLessEqual(int(cmd[cmd.index("--ear_limit") + 1]), 50)

        # Ablations: train passes --dry_run, eval passes _dryrun tag and _dryrun checkpoint.
        abl_cmd, _ = by_step["abl_A_noaug"]
        self.assertIn("--dry_run", abl_cmd)
        eval_abl_cmd, eval_abl_dep = by_step["eval_abl_A_noaug"]
        self.assertEqual(eval_abl_cmd[eval_abl_cmd.index("--tag") + 1], "abl_A_noaug_dryrun")
        self.assertTrue(eval_abl_cmd[eval_abl_cmd.index("--checkpoint") + 1]
                        .endswith("abl_A_noaug_dryrun_best.pth"))
        self.assertTrue(eval_abl_dep.endswith("abl_A_noaug_dryrun_best.pth"))

        # Final runs: pass --dry_run so checkpoints/results go to *_dryrun*.
        self.assertIn("--dry_run", by_step["final_emotion"][0])
        self.assertIn("--dry_run", by_step["final_multitask"][0])

        # Analysis: eval + calibrate + multitask eval all pass _dryrun tag and --checkpoint.
        ev_cmd, ev_dep = by_step["eval_emotion"]
        self.assertEqual(ev_cmd[ev_cmd.index("--tag") + 1], "emotion_dryrun")
        self.assertTrue(ev_cmd[ev_cmd.index("--checkpoint") + 1]
                        .endswith("emotion_dryrun_best.pth"))
        self.assertIn("--robustness_limit", ev_cmd)
        self.assertTrue(ev_dep.endswith("emotion_dryrun_best.pth"))

        cal_cmd, cal_dep = by_step["calib_emotion"]
        self.assertEqual(cal_cmd[cal_cmd.index("--tag") + 1], "emotion_dryrun")
        self.assertTrue(cal_cmd[cal_cmd.index("--checkpoint") + 1]
                        .endswith("emotion_dryrun_best.pth"))
        self.assertTrue(cal_dep.endswith("emotion_dryrun_best.pth"))

        mt_ev_cmd, mt_ev_dep = by_step["eval_multitask_emotion"]
        self.assertEqual(mt_ev_cmd[mt_ev_cmd.index("--tag") + 1], "multitask_dryrun_emotion")
        self.assertTrue(mt_ev_cmd[mt_ev_cmd.index("--checkpoint") + 1]
                        .endswith("multitask_dryrun_best.pth"))
        self.assertTrue(mt_ev_dep.endswith("multitask_dryrun_best.pth"))

        # Crop sensitivity: tagged emotion_dryrun with --checkpoint and --limit.
        crop_cmd, crop_dep = by_step["crop_sensitivity"]
        self.assertEqual(crop_cmd[crop_cmd.index("--tag") + 1], "emotion_dryrun")
        self.assertTrue(crop_cmd[crop_cmd.index("--checkpoint") + 1]
                        .endswith("emotion_dryrun_best.pth"))
        self.assertIn("--limit", crop_cmd)
        self.assertTrue(crop_dep.endswith("emotion_dryrun_best.pth"))

    def test_main_dry_run_loads_dryrun_state_path(self):
        loaded_paths = []

        def fake_load(path=None):
            loaded_paths.append(path)
            return {"done": {}}

        with mock.patch.object(sys, "argv", ["run_sweep", "--dry_run", "--stage", "report"]), \
             mock.patch.object(run_sweep, "load_state", side_effect=fake_load), \
             mock.patch.object(run_sweep, "write_report"):
            run_sweep.main()

        self.assertEqual(loaded_paths, [run_sweep.state_path_for(True)])

    def test_write_report_dry_run_does_not_overwrite_docs_ablations(self):
        real_report = os.path.join(self.docs_dir, "ABLATIONS.md")
        with open(real_report, "w") as f:
            f.write("REAL PUBLISHED TABLES\n")

        with open(os.path.join(self.results_dir, "emotion_dryrun.json"), "w") as f:
            json.dump({"test_acc": 0.1234, "split_is_clean": True,
                       "config": {"epochs": 1}}, f)

        args = _make_args(tasks=["emotion"], subsample=0.02, dry_run=True)
        with mock.patch.object(run_sweep, "RESULTS_DIR", self.results_dir), \
             mock.patch.object(run_sweep, "DOCS_DIR", self.docs_dir):
            run_sweep.write_report(args)

        with open(real_report) as f:
            self.assertEqual(f.read(), "REAL PUBLISHED TABLES\n")

        dry_report = os.path.join(self.results_dir, "ABLATIONS_dryrun.md")
        self.assertTrue(os.path.exists(dry_report))
        with open(dry_report) as f:
            content = f.read()
        self.assertIn("REHEARSAL OUTPUT", content)
        self.assertIn("0.1234", content)


if __name__ == "__main__":
    unittest.main()
