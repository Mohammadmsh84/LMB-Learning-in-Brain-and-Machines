"""Validate classifier mathematics, EEG isolation and saved result aggregation."""
from __future__ import annotations
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier, KernelDensity, NearestCentroid
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import f1_score
from classifiers import KNN, NearestMean, GaussianNaiveBayes, ParzenWindow
from common import ROOT, RESULTS, SEED, write_json
from eeg_features import (extract_handcrafted, FEATURE_NAMES, segment_trials,
                          load_subject, subject_ids)
def run():
    checks = []
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(75, 4))
    y = np.repeat([0, 1, 2], 25)
    x[:, 0] += 2*y
    test = rng.normal(size=(19, 4))
    for manual, reference in [(KNN(5), KNeighborsClassifier(5)),
                               (NearestMean(), NearestCentroid()),
                               (GaussianNaiveBayes(), GaussianNB())]:
        a, b = manual.fit(x, y).predict(test), reference.fit(x, y).predict(test)
        assert np.array_equal(a, b), type(manual).__name__
        checks.append(type(manual).__name__+" matches independent reference")
    h = 0.73
    parzen = ParzenWindow(h).fit(x, y)
    independent = np.column_stack([
        KernelDensity(bandwidth=h).fit(x[y == c]).score_samples(test)
        + np.log(np.mean(y == c)) for c in [0, 1, 2]])
    assert np.allclose(parzen.decision_function(test), independent, atol=1e-10)
    assert np.isfinite(parzen.decision_function(test*1e5)).all()
    checks.append("Parzen log densities match independent KDE; no underflow")
    t = np.arange(5000)/500
    sine = np.sin(2*np.pi*10*t)
    trials = np.broadcast_to(sine, (21, 2, 5000)).copy()
    labels = np.tile([-1, 0, 1], 7)
    features, yy, groups = extract_handcrafted(trials, labels)
    assert features.shape == (63, 80)
    alpha = [FEATURE_NAMES.index(ear+"_alpha_relative_PSD") for ear in ["R", "L"]]
    assert np.all(features[:, alpha] > .99)
    for band in ["delta", "theta", "beta", "gamma"]:
        assert np.max(features[:, FEATURE_NAMES.index("R_"+band+"_relative_PSD")]) < .001
    segments, _, _ = segment_trials(trials, labels)
    assert np.array_equal(segments[0, :, 1250:], segments[1, :, :1250])
    assert np.array_equal(segments[1, :, 1250:], segments[2, :, :1250])
    checks.append("10-Hz synthetic signal has alpha relative PSD >99%")
    checks.append("Segments have exact 50% overlap and trial-preserving labels")
    # Force the cache-only path even when original MAT files are still present.
    with tempfile.TemporaryDirectory(dir=RESULTS, prefix=".cache-check-") as temp:
        cache_root = Path(temp)
        for sid in subject_ids():
            folder = cache_root / str(sid)
            folder.mkdir()
            source = ROOT / "data/Q2" / str(sid) / "ears_lossless.npz"
            (folder / source.name).symlink_to(source)
            original, labels, info = load_subject(sid)
            cached, cached_labels, cached_info = load_subject(sid, cache_root)
            assert cached.dtype == np.float64
            assert np.array_equal(original, cached)
            assert np.array_equal(labels, cached_labels)
            assert np.array_equal(info["nonfinite_per_original_channel"],
                                   cached_info["nonfinite_per_original_channel"])
            recomputed_features, _, _ = extract_handcrafted(cached, cached_labels)
            with np.load(RESULTS / f"features_handcrafted/subject_{sid}.npz") as z:
                assert np.array_equal(recomputed_features, z["X"])
    checks.append("Lossless cache-only inputs reproduce all 15 original feature matrices exactly")
    for rep in ["handcrafted", "singlem"]:
        audit_file = RESULTS / f"eeg_{rep}_audit.json"
        if not audit_file.exists(): continue
        audits = json.loads(audit_file.read_text())
        folds = pd.read_csv(RESULTS / f"eeg_{rep}_folds.csv")
        subjects = pd.read_csv(RESULTS / f"eeg_{rep}_subjects.csv")
        summary = pd.read_csv(RESULTS / f"eeg_{rep}_summary.csv")
        assert len(audits) == 90 and len(folds) == 360 and len(subjects) == 120
        for sid in subjects.subject.unique():
            with np.load(RESULTS / f"features_{rep}/subject_{sid}.npz") as z:
                xx, yy, gg = z["X"], z["y"], z["groups"]
                assert np.isfinite(xx).all()
            these = [a for a in audits if a["subject"] == sid]
            for method in ["F-test", "MI"]:
                seen = []
                for a in [a for a in these if a["selector"] == method]:
                    tr, va = a["train_segment_indices"], a["valid_segment_indices"]
                    assert set(gg[tr]).isdisjoint(set(gg[va]))
                    assert len(tr) == 42 and len(va) == 21
                    assert np.allclose(xx[tr].mean(0), a["scaler_mean"])
                    assert set(a["oversampled_train_rows"]).issubset(tr)
                    assert len(a["selected_indices"]) == 20
                    seen.extend(va)
                assert sorted(seen) == list(range(63))
        recomputed = folds.groupby(["subject", "selector", "model"]).f1_macro.mean()
        for _, row in subjects.iterrows():
            assert np.isclose(row.f1_macro,
                recomputed.loc[(row.subject, row.selector, row.model)])
        for _, row in summary.iterrows():
            v = subjects[(subjects.selector == row.selector) &
                         (subjects.model == row.model)].f1_macro
            assert np.isclose(v.mean(), row.f1_macro_mean)
            assert np.isclose(v.std(ddof=1), row.f1_macro_std)
        checks.append(rep+": 15 subjects, 360 fits, isolated trials, train-only scaling")
        checks.append(rep+": fold means and between-subject sample SD recompute exactly")
    q1 = json.loads((RESULTS / "q1_results.json").read_text())
    with np.load(ROOT / "data/breast_cancer.npz") as z: y = z["y"]
    assert not set(q1["train_indices"]) & set(q1["test_indices"])
    for model, pred in q1["predictions"].items():
        assert np.isclose(f1_score(y[q1["test_indices"]], pred, average="macro"),
                           q1["test_metrics"][model]["f1_macro"])
    subsets = json.loads((RESULTS / "q1_subsets.json").read_text())
    for repeat in range(10):
        sets = [set(a["indices"]) for a in subsets if a["repeat"] == repeat]
        assert all(a.issubset(b) for a,b in zip(sets, sets[1:]))
        assert sets[-1] == set(q1["train_indices"])
    size = pd.read_csv(RESULTS / "q1_training_size_runs.csv")
    for model, res in q1["test_metrics"].items():
        v = size[(size.fraction == 1) & (size.model == model)]
        assert np.allclose(v.f1_macro, res["f1_macro"])
    checks.append("Q1: test set untouched, nested training subsets, full-size fit consistent")
    if (RESULTS / "singlem_metadata.json").exists():
        meta = json.loads((RESULTS / "singlem_metadata.json").read_text())
        actual = hashlib.sha256((ROOT / meta["checkpoint"]).read_bytes()).hexdigest()
        assert actual == meta["checkpoint_sha256"]
        checks.append("SingLEM: real checkpoint SHA-256 verified")
    write_json(RESULTS / "validation.json", {"status": "passed", "checks": checks})
    for check in checks: print("PASS:", check)
    print(f"ALL {len(checks)} CHECKS PASSED")
if __name__ == "__main__": run()