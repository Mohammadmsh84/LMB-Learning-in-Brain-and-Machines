"""Trial-stratified within-subject CV, identical for both representations.
All scaling, filter ranking and random oversampling fit TRAINING rows only.
Parameters and k=20 features are fixed before inspecting validation results.
"""
from __future__ import annotations
import argparse
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, accuracy_score
from xgboost import XGBClassifier
from classifiers import Standardizer
from common import ROOT, RESULTS, SEED, write_json
LABELS = [-1, 0, 1]
TOP_K = 20
MODEL_NAMES = ["SVM", "LDA", "DecisionTree", "XGBoost"]
def make_models(seed, n_classes):
    return {
        "SVM": SVC(C=1.0, kernel="rbf", gamma="scale"),
        "LDA": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        "DecisionTree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=3,
                                                 random_state=seed),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=2,
                                  learning_rate=0.05, subsample=1.0,
                                  colsample_bytree=1.0, reg_lambda=1.0,
                                  objective="multi:softprob" if n_classes > 2
                                            else "binary:logistic",
                                  eval_metric="mlogloss" if n_classes > 2
                                              else "logloss",
                                  tree_method="hist", random_state=seed,
                                  n_jobs=1),
    }
def oversample_indices(y, seed):
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    parts = []
    for c, n in zip(classes, counts):
        idx = np.flatnonzero(y == c)
        extra = rng.choice(idx, int(counts.max()-n), replace=True)
        parts.append(np.concatenate([idx, extra]))
    return rng.permutation(np.concatenate(parts))
def rank_features(x, y, method, seed):
    if method == "F-test":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            scores, _ = f_classif(x, y)
    elif method == "MI":
        scores = mutual_info_classif(x, y, discrete_features=False,
                                     n_neighbors=3, random_state=seed)
    else:
        raise ValueError(method)
    scores = np.nan_to_num(scores, nan=-np.inf, posinf=np.finfo(float).max)
    selected = np.argsort(-scores, kind="stable")[:min(TOP_K, x.shape[1])]
    return selected, scores
def run(representation="handcrafted"):
    folder = RESULTS / f"features_{representation}"
    files = sorted(folder.glob("subject_*.npz"),
                   key=lambda p: int(p.stem.split("_")[-1]))
    if len(files) != 15: raise ValueError("Expected feature files for all 15 subjects")
    rows, predictions, audits, baselines = [], [], [], []
    for file in files:
        sid = int(file.stem.split("_")[-1])
        with np.load(file) as z:
            x, y, groups = z["X"], z["y"], z["groups"]
            trial_labels, names = z["trial_labels"], z["feature_names"]
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED+sid)
        tested = []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The least populated class")
            splits = list(cv.split(np.arange(21), trial_labels))
        for fold, (trials_tr, trials_te) in enumerate(splits, 1):
            seed = SEED + 100*sid + fold
            train = np.flatnonzero(np.isin(groups, trials_tr))
            valid = np.flatnonzero(np.isin(groups, trials_te))
            assert set(groups[train]).isdisjoint(set(groups[valid]))
            assert len(train) == 42 and len(valid) == 21
            tested.extend(valid.tolist())
            scaler = Standardizer().fit(x[train])
            xtr, xva = scaler.transform(x[train]), scaler.transform(x[valid])
            classes, encoded = np.unique(y[train], return_inverse=True)
            balanced = oversample_indices(y[train], seed)
            majority = classes[np.bincount(encoded).argmax()]
            baseline = np.full(len(valid), majority)
            baselines.append({"subject": sid, "fold": fold,
                              "f1_macro": f1_score(y[valid], baseline,
                                  labels=LABELS, average="macro", zero_division=0),
                              "accuracy": accuracy_score(y[valid], baseline)})
            for selector in ["F-test", "MI"]:
                selected, scores = rank_features(xtr, y[train], selector, seed)
                audits.append({"representation": representation, "subject": sid,
                    "fold": fold, "selector": selector,
                    "train_trials_1based": trials_tr+1,
                    "valid_trials_1based": trials_te+1,
                    "train_segment_indices": train, "valid_segment_indices": valid,
                    "train_class_counts": {str(c): int((y[train] == c).sum()) for c in LABELS},
                    "valid_class_counts": {str(c): int((y[valid] == c).sum()) for c in LABELS},
                    "balanced_class_counts": {str(c): int((y[train][balanced] == c).sum()) for c in LABELS},
                    "oversampled_train_rows": train[balanced],
                    "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_,
                    "selected_indices": selected, "selected_names": names[selected],
                    "scores": np.where(np.isfinite(scores), scores, -1e300)})
                models = make_models(seed, len(classes))
                for name, model in models.items():
                    model.fit(xtr[balanced][:, selected], encoded[balanced])
                    pred = classes[model.predict(xva[:, selected]).astype(int)]
                    f1 = f1_score(y[valid], pred, labels=LABELS,
                                   average="macro", zero_division=0)
                    rows.append({"representation": representation, "subject": sid,
                        "fold": fold, "selector": selector, "model": name,
                        "f1_macro": f1, "accuracy": accuracy_score(y[valid], pred),
                        # Also retained to expose the effect of absent classes.
                        "f1_macro_observed_labels": f1_score(y[valid], pred,
                                                  average="macro", zero_division=0)})
                    predictions.append({"subject": sid, "fold": fold,
                        "selector": selector, "model": name, "indices": valid,
                        "true": y[valid], "predicted": pred})
        assert sorted(tested) == list(range(63))
        print(f"EEG {representation}: subject {sid} finished", flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS / f"eeg_{representation}_folds.csv", index=False)
    subject = results.groupby(["subject", "selector", "model"], as_index=False)[
        ["f1_macro", "accuracy", "f1_macro_observed_labels"]].mean()
    subject.to_csv(RESULTS / f"eeg_{representation}_subjects.csv", index=False)
    summary = subject.groupby(["selector", "model"])[
        ["f1_macro", "accuracy", "f1_macro_observed_labels"]].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(filter(None, c)) if isinstance(c, tuple)
                       else c for c in summary.columns]
    summary = summary.sort_values("f1_macro_mean", ascending=False)
    summary.to_csv(RESULTS / f"eeg_{representation}_summary.csv", index=False)
    best = summary.iloc[0]
    subject[(subject.selector == best.selector) & (subject.model == best.model)].to_csv(
        RESULTS / f"eeg_{representation}_best_subjects.csv", index=False)
    write_json(RESULTS / f"eeg_{representation}_audit.json", audits)
    write_json(RESULTS / f"eeg_{representation}_predictions.json", predictions)
    pd.DataFrame(baselines).to_csv(RESULTS / f"eeg_{representation}_baseline.csv", index=False)
    write_json(RESULTS / "eeg_protocol.json", {
        "seed": SEED, "split_seed": "seed+subject_id", "folds": 3,
        "stratification_unit": "whole trial", "k_features": TOP_K,
        "macro_labels": LABELS, "undefined_f1": 0,
        "between_subject_std_ddof": 1,
        "oversampling": "random duplicates to largest observed TRAIN class",
        "hyperparameters": {"SVM": "RBF,C=1,gamma=scale",
            "LDA": "lsqr,shrinkage=auto", "DecisionTree": "max_depth=3,min_samples_leaf=3",
            "XGBoost": "100 trees,depth=2,eta=.05,lambda=1,hist,n_jobs=1"}})
    print(summary.to_string(index=False), flush=True)
    return summary
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--representation", choices=["handcrafted", "singlem"],
                        default="handcrafted")
    run(parser.parse_args().representation)