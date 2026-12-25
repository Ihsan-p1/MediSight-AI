"""Tests for the two experiments that score every person once. No dataset, GPU or checkpoint needed."""

import unittest
from collections import Counter

import numpy as np

# Frame counts shaped like DDD's: a few large people, many small ones.
SUBJECTS = [f"P{i:02d}" for i in range(28) for _ in range(40 + 13 * i)]


class TestFolds(unittest.TestCase):

    def test_everybody_is_tested_exactly_once(self):
        from experiments.person_folds import make_folds
        tested = [p for fold in make_folds(SUBJECTS) for p in fold["test"]]
        self.assertEqual(Counter(tested), Counter(sorted(set(SUBJECTS))))

    def test_nobody_is_in_two_groups_of_a_fold(self):
        from experiments.person_folds import fold_indices, make_folds
        for fold in make_folds(SUBJECTS):
            groups = [{SUBJECTS[i] for i in part} for part in fold_indices(SUBJECTS, fold)]
            self.assertFalse(groups[0] & groups[1])
            self.assertFalse(groups[0] & groups[2])
            self.assertFalse(groups[1] & groups[2])
            self.assertEqual([len(g) for g in groups], [20, 4, 4])

    def test_every_frame_is_used_in_every_fold(self):
        from experiments.person_folds import fold_indices, make_folds
        for fold in make_folds(SUBJECTS):
            used = sorted(i for part in fold_indices(SUBJECTS, fold) for i in part)
            self.assertEqual(used, list(range(len(SUBJECTS))))

    def test_folds_do_not_change_between_runs(self):
        from experiments.person_folds import make_folds
        self.assertEqual(make_folds(SUBJECTS), make_folds(SUBJECTS))

    def test_per_person_scores(self):
        from experiments.person_folds import by_person
        got = by_person(["A", "A", "B", "B"], [0, 1, 0, 1], [0, 0, 0, 1])
        self.assertEqual(got["A"], {"n": 2, "accuracy": 0.5, "drowsy_share": 0.5})
        self.assertEqual(got["B"]["accuracy"], 1.0)


class TestEyeShare(unittest.TestCase):

    def test_the_tested_persons_labels_cannot_change_the_threshold(self):
        """The whole point of the experiment: flip every label of A and A's threshold stays."""
        from experiments.ear_by_person import thresholds
        rng = np.random.default_rng(0)
        people = {p: (list(rng.uniform(.1, .4, 60)), [0] * 30 + [1] * 30) for p in "ABCD"}
        before = thresholds(people)["A"]
        ears, labels = people["A"]
        people["A"] = (ears, [1 - y for y in labels])
        self.assertEqual(thresholds(people)["A"], before)

    def test_people_with_one_class_get_a_threshold_but_do_not_set_the_share(self):
        from experiments.ear_by_person import thresholds
        ears = [.1] * 30 + [.3] * 30
        people = {p: (ears, [0] * 30 + [1] * 30) for p in "ABC"}
        before = thresholds(people)["A"]
        people["D"] = (ears, [0] * 60)
        after = thresholds(people)
        self.assertEqual(after["A"], before)
        self.assertGreater(after["D"], 0)

    def test_a_frame_without_a_face_counts_as_not_drowsy(self):
        from experiments.ear_by_person import _confusion
        self.assertEqual(_confusion([None, .1], [0, 0], .2).tolist(), [[1, 1], [0, 0]])

    def test_the_other_peoples_labels_do_change_it(self):
        from experiments.ear_by_person import thresholds
        ears = [.1] * 30 + [.3] * 30
        people = {p: (ears, [0] * 30 + [1] * 30) for p in "ABC"}
        before = thresholds(people)["A"]
        people["B"] = (ears, [1] * 30 + [0] * 30)
        self.assertNotEqual(thresholds(people)["A"], before)


if __name__ == "__main__":
    unittest.main()
