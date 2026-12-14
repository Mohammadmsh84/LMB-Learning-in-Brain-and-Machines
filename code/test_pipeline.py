"""Meaningful checks of split isolation, frame timing, HMAX and missing-response handling."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, ndimage
from threadpoolctl import threadpool_limits

from common import frame_counts, load_manifest, read_config
from hmax import HMAX
from mlp import softmax, SoftmaxMLP
from behavioral_plan import build_schedule
from analyze_behavioral import summarize, validate_trials, paired_conditions


class Checks(unittest.TestCase):
    def test_frame_quantization(self):
        self.assertEqual(frame_counts(100), {"fixation": 50, "stimulus": 2, "isi": 3, "mask": 8})
        self.assertEqual(frame_counts(200)["stimulus"], 4)
        with self.assertRaises(ValueError):
            frame_counts(60)
        self.assertEqual(frame_counts(60, True)["stimulus"], 1)

    def test_s1_fft_matches_direct_convolution(self):
        h = HMAX(read_config())
        rng = np.random.default_rng(42)
        image = rng.random((256, 256), dtype=np.float32)
        actual = h.s1(image)[0][0]
        kernel = h._kernels[0]
        convolution = signal.fftconvolve(np.pad(image, 10, mode="reflect"), kernel, mode="same")[10:-10, 10:-10]
        mean = ndimage.uniform_filter(image, size=7, mode="reflect")
        energy = ndimage.uniform_filter(image*image, size=7, mode="reflect") - mean*mean
        expected = np.clip(np.abs(convolution)/np.sqrt(np.maximum(energy*49, 1e-8)), 0, 1)
        np.testing.assert_allclose(actual, expected, atol=2e-6)

    def test_hmax_exact_prototype_match(self):
        cfg = read_config()
        h = HMAX(cfg)
        rng = np.random.default_rng(3)
        bands = [rng.random((4, 12, 12), dtype=np.float32) for _ in range(4)]
        for size in cfg["patch_sizes"]:
            h.prototypes[size] = h.patches(bands[0], size)[:3]
        with threadpool_limits(limits=1):
            c2 = h.c2(bands)
        np.testing.assert_allclose(c2, np.ones(6), atol=3e-6)
        bad = [{"split": "test"}]
        with self.assertRaises(ValueError):
            h.imprint(bad, lambda row: bands)

    def test_two_logit_softmax_and_learning(self):
        p = softmax(np.array([[1000, 1001], [-1000, -1001]], dtype=np.float64))
        np.testing.assert_allclose(p.sum(axis=1), 1)
        confidence = p.max(axis=1)
        np.testing.assert_allclose(abs(p[:, 1]-p[:, 0]), 2*confidence-1)
        rng = np.random.default_rng(1)
        x = rng.normal(size=(80, 2)).astype(np.float32)
        y = (x[:, 0] > 0).astype(int)
        with threadpool_limits(limits=1):
            model = SoftmaxMLP(hidden=(8,), max_epochs=120, seed=4).fit(x[:60], y[:60], x[60:], y[60:])
            self.assertGreater((model.predict_proba(x[60:]).argmax(1) == y[60:]).mean(), 0.8)

    def test_schedule_and_split_isolation(self):
        manifest = load_manifest()
        self.assertEqual(manifest.split.value_counts().to_dict(), {"test": 600, "fit": 480, "validation": 120})
        self.assertEqual(manifest.groupby("pixel_sha256").split.nunique().max(), 1)
        plan = build_schedule(manifest, "P01")
        baseline = plan[plan.session == "baseline"]
        self.assertEqual(len(baseline), 1200)
        self.assertEqual(baseline.stimulus_id.nunique(), 1200)
        self.assertEqual(set(baseline[baseline.phase == "train"].stimulus_id) & set(baseline[baseline.phase == "test"].stimulus_id), set())
        for block, rows in baseline.groupby("block"):
            self.assertEqual(len(rows), 120)
            self.assertTrue((rows.groupby(["category", "true_label"]).size() == 15).all())
        bonus_ids = set(baseline[baseline.block >= 9].stimulus_id)
        for condition in ["noise", "rotation"]:
            self.assertEqual(set(plan[plan.session == condition].stimulus_id), bonus_ids)

    def test_missing_is_not_an_error_and_duplicates_fail(self):
        manifest = load_manifest()
        frame = build_schedule(manifest, "P01").query("session == 'baseline' and phase == 'test'").head(3).copy()
        frame["choice"] = [int(frame.iloc[0].true_label), 1-int(frame.iloc[1].true_label), np.nan]
        frame["correct"] = [1, 0, np.nan]
        frame["confidence"] = [10, 90, np.nan]
        frame["decision_rt_ms"] = [700, 900, np.nan]
        validated = validate_trials(frame, manifest)
        summary = summarize(validated, ["subject_id", "condition"])
        all_row = summary[summary.category == "All"].iloc[0]
        self.assertEqual(all_row.n_responses, 2)
        self.assertEqual(all_row.n_missing_choice, 1)
        self.assertEqual(all_row.accuracy, 0.5)
        self.assertAlmostEqual(all_row.confidence_correct, 0.1)
        self.assertAlmostEqual(all_row.confidence_incorrect, 0.9)
        with self.assertRaises(ValueError):
            validate_trials(pd.concat([frame, frame.iloc[:1]]), manifest)

    def test_paired_challenge_uses_only_same_answered_images(self):
        original = pd.DataFrame({"subject_id": ["X"]*3, "condition": ["original"]*3,
                                 "stimulus_id": ["A", "B", "C"], "category": ["Head"]*3,
                                 "choice": [1, 0, 1], "correct": [1, 1, 1],
                                 "confidence": [90, 60, 50], "decision_rt_ms": [500, 600, 700]})
        challenge = original.iloc[[1, 0]].copy()
        challenge["condition"] = "noise"
        challenge["choice"] = [np.nan, 0]
        challenge["correct"] = [np.nan, 0]
        challenge["confidence"] = [np.nan, 40]
        challenge["decision_rt_ms"] = [np.nan, 800]
        result = paired_conditions(pd.concat([original, challenge]))
        row = result[result.category == "All"].iloc[0]
        self.assertEqual(row.n_matched_stimuli, 2)
        self.assertEqual(row.n_paired_choices, 1)
        self.assertEqual(row.accuracy_change, -1)
        self.assertAlmostEqual(row.confidence_change, -0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
