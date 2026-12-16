"""Validate real trial CSVs; summarize accuracy, both RTs, confidence and model overlap."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ROOT, CATEGORIES, load_manifest

REQUIRED = ["subject_id", "session", "block", "trial_in_block", "trial", "phase", "stimulus_id",
            "true_label", "category", "condition", "choice", "correct", "confidence", "decision_rt_ms"]


def validate_trials(frame, manifest):
    absent = set(REQUIRED) - set(frame.columns)
    if absent:
        raise ValueError(f"Missing columns: {sorted(absent)}")
    frame = frame.copy()
    if "is_practice" in frame:
        frame = frame[pd.to_numeric(frame.is_practice, errors="coerce").fillna(0) == 0].copy()
    frame = frame[frame.session != "demo"].copy()
    key = ["subject_id", "session", "trial"]
    if frame.duplicated(key).any():
        raise ValueError("Duplicate participant/session/trial rows found; do not concatenate duplicate copies.")
    numeric = ["true_label", "choice", "correct", "confidence", "decision_rt_ms",
               "decision_prompt_rt_ms", "confidence_rt_ms", "block", "trial", "trial_in_block"]
    for column in numeric:
        if column in frame:
            before = frame[column]
            frame[column] = pd.to_numeric(before, errors="coerce")
            if (before.notna() & frame[column].isna()).any():
                raise ValueError(f"Non-numeric non-missing values in {column}.")
    for column in ["true_label", "choice", "correct"]:
        if not frame[column].dropna().isin([0, 1]).all():
            raise ValueError(f"{column} must be 0, 1, or missing.")
    if frame.true_label.isna().any():
        raise ValueError("True labels cannot be missing.")
    if not frame.confidence.dropna().between(0, 100).all():
        raise ValueError("Confidence must be in [0,100], with missing left empty.")
    observed = frame.choice.notna()
    if (frame.loc[observed, "correct"] != (frame.loc[observed, "choice"] == frame.loc[observed, "true_label"]).astype(int)).any():
        raise ValueError("Correctness is inconsistent with the recorded choice and true label.")
    if frame.loc[~observed, "correct"].notna().any():
        raise ValueError("A missing choice must have missing correctness, not a forced zero.")
    if frame.loc[~observed, "confidence"].notna().any():
        raise ValueError("Confidence without a choice cannot be interpreted.")
    if not frame.decision_rt_ms.dropna().gt(0).all():
        raise ValueError("Observed decision RTs must be positive milliseconds.")
    if (observed & frame.decision_rt_ms.isna()).any():
        raise ValueError("A choice needs a recorded response time.")
    meta = manifest.set_index("stimulus_id")
    if not frame.stimulus_id.isin(meta.index).all():
        raise ValueError("An unknown stimulus ID was found.")
    lookup = meta.loc[frame.stimulus_id]
    if not np.array_equal(frame.true_label.to_numpy(), lookup.true_label.to_numpy()):
        raise ValueError("True labels differ from the frozen manifest.")
    if not np.array_equal(frame.category.to_numpy(), lookup.category.to_numpy()):
        raise ValueError("Categories differ from the frozen manifest.")
    actual_phase = np.where(lookup.split.to_numpy() == "test", "test", "train")
    if not np.array_equal(frame.phase.to_numpy(), actual_phase):
        raise ValueError("Train/test phase differs from the frozen model split.")
    if not frame.condition.isin(["original", "noise", "rotation"]).all():
        raise ValueError("Unknown condition.")
    frame["confidence_normalized"] = frame.confidence / 100
    return frame


def summarize(frame, group_columns):
    records = []
    for keys, subset in frame.groupby(group_columns, sort=True, dropna=False):
        if len(group_columns) == 1:
            keys = keys if isinstance(keys, tuple) else (keys,)
        for category in ["All"] + CATEGORIES:
            f = subset if category == "All" else subset[subset.category == category]
            if f.empty:
                continue
            numeric = lambda name: pd.to_numeric(f[name], errors="coerce") if name in f else pd.Series(dtype=float)
            conf_correct = f.loc[f.correct == 1, "confidence_normalized"]
            conf_incorrect = f.loc[f.correct == 0, "confidence_normalized"]
            records.append({**dict(zip(group_columns, keys)), "category": category,
                            "n_trials": len(f), "n_responses": int(f.choice.notna().sum()),
                            "n_missing_choice": int(f.choice.isna().sum()),
                            "n_confidence": int(f.confidence.notna().sum()),
                            "accuracy": f.correct.mean(), "accuracy_sd_trials": f.correct.std(),
                            "decision_rt_ms_mean": f.decision_rt_ms.mean(),
                            "decision_rt_ms_median": f.decision_rt_ms.median() if f.decision_rt_ms.notna().any() else np.nan,
                            "decision_rt_ms_sd": f.decision_rt_ms.std(),
                            "decision_prompt_rt_ms_mean": numeric("decision_prompt_rt_ms").mean(),
                            "confidence_rt_ms_mean": numeric("confidence_rt_ms").mean(),
                            "confidence_mean": f.confidence_normalized.mean(),
                            "confidence_sd": f.confidence_normalized.std(),
                            "confidence_correct": conf_correct.mean(),
                            "confidence_incorrect": conf_incorrect.mean(),
                            "n_correct_confidence": int(conf_correct.notna().sum()),
                            "n_incorrect_confidence": int(conf_incorrect.notna().sum()),
                            "n_timing_bad": int((numeric("timing_ok") == 0).sum())})
    return pd.DataFrame(records)


def compare_to_models(test, models):
    records = []
    for (subject, condition), human in test.groupby(["subject_id", "condition"]):
        for category in ["All"] + CATEGORIES:
            h = human if category == "All" else human[human.category == category]
            h = h[h.choice.notna()]
            for (representation, name), model in models[models.condition == condition].groupby(["representation", "model"]):
                merged = h.merge(model, on="stimulus_id", suffixes=("_human", "_model"), validate="one_to_one")
                if merged.empty:
                    continue
                records.append({"subject_id": subject, "condition": condition, "category": category,
                                "representation": representation, "model": name, "n_matched": len(merged),
                                "human_accuracy": merged.correct_human.mean(),
                                "human_confidence": merged.confidence_normalized.mean(),
                                "human_confidence_n": int(merged.confidence_normalized.notna().sum()),
                                "model_accuracy": merged.correct_model.mean(),
                                "model_confidence": merged.confidence_model.mean(),
                                "choice_agreement": (merged.choice == merged.predicted_label).mean()})
    return pd.DataFrame(records)


def paired_conditions(test):
    """Use exactly matched stimulus IDs when comparing original with each challenge."""
    records = []
    for subject, subject_trials in test.groupby("subject_id"):
        original = subject_trials[subject_trials.condition == "original"]
        for condition in ["noise", "rotation"]:
            challenge = subject_trials[subject_trials.condition == condition]
            if challenge.empty:
                continue
            pairs = original.merge(challenge, on="stimulus_id", suffixes=("_original", "_challenge"), validate="one_to_one")
            for category in ["All"] + CATEGORIES:
                f = pairs if category == "All" else pairs[pairs.category_original == category]
                valid_choice = f.choice_original.notna() & f.choice_challenge.notna()
                valid_conf = f.confidence_original.notna() & f.confidence_challenge.notna()
                p = f[valid_choice]
                c = f[valid_conf]
                records.append({"subject_id": subject, "challenge": condition, "category": category,
                                "n_matched_stimuli": len(f), "n_paired_choices": len(p), "n_paired_confidence": len(c),
                                "accuracy_original": p.correct_original.mean(),
                                "accuracy_challenge": p.correct_challenge.mean(),
                                "accuracy_change": p.correct_challenge.mean()-p.correct_original.mean(),
                                "confidence_original": c.confidence_original.mean()/100,
                                "confidence_challenge": c.confidence_challenge.mean()/100,
                                "confidence_change": (c.confidence_challenge.mean()-c.confidence_original.mean())/100,
                                "rt_original_ms": p.decision_rt_ms_original.mean(),
                                "rt_challenge_ms": p.decision_rt_ms_challenge.mean()})
    return pd.DataFrame(records)


def plot_humans(subject_summary, group_summary, matched, figure_dir):
    figure_dir.mkdir(parents=True, exist_ok=True)
    condition_order = [x for x in ["original", "noise", "rotation"] if x in subject_summary.condition.unique()]
    fig, axes = plt.subplots(len(condition_order), 3, figsize=(12, 3.2*len(condition_order)), squeeze=False)
    metrics = [("accuracy", "Accuracy", (0, 1)), ("decision_rt_ms_mean", "Decision RT from stimulus (ms)", None),
               ("confidence_mean", "Confidence (0-100)", (0, 100))]
    for row, condition in enumerate(condition_order):
        for col, (metric, label, limits) in enumerate(metrics):
            ax = axes[row, col]
            for subject, f in subject_summary[subject_summary.condition == condition].groupby("subject_id"):
                y = f.set_index("category").reindex(CATEGORIES)[metric]
                y = y*100 if metric == "confidence_mean" else y
                ax.plot(np.arange(4), y, "o-", label=subject, alpha=0.6)
            g = group_summary[group_summary.condition == condition].set_index("category").reindex(CATEGORIES)
            y = g[metric+"_group_mean"]
            y = y*100 if metric == "confidence_mean" else y
            ax.plot(np.arange(4), y, "s--", color="black", linewidth=2, label="Subject mean")
            ax.set(xticks=np.arange(4), xticklabels=["Head", "Near", "Middle", "Far"],
                   title=f"{condition} / {label}", ylabel=label)
            if limits:
                ax.set_ylim(*limits)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "human_performance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    if not matched.empty:
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for name, marker in [("SVM", "o"), ("MLP", "s")]:
            f = matched[(matched.model == name) & (matched.representation == "Full") & (matched.category != "All")]
            ax.scatter(f.model_confidence, f.model_accuracy, marker=marker, alpha=0.65, label=name)
        human = subject_summary[subject_summary.category != "All"]
        ax.scatter(human.confidence_mean, human.accuracy, marker="^", color="black", label="Human")
        ax.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence (model 0.5-1; human 0-1)", ylabel="Accuracy")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / "human_model_confidence.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


def analyze(files, output_dir, figure_dir, manifest, model_path=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    if not files:
        status = {"status": "awaiting_real_participants", "n_subjects": 0,
                  "complete_for_submission": False,
                  "message": "No participant results have been collected. No human performance is invented."}
        (output_dir / "quality.json").write_text(json.dumps(status, indent=2))
        return status
    frame = validate_trials(pd.concat([pd.read_csv(p, dtype={"subject_id": str}) for p in files], ignore_index=True), manifest)
    if frame.empty:
        raise ValueError("No non-practice trial rows found.")
    frame.to_csv(output_dir / "trials_combined.csv", index=False)
    test = frame[frame.phase == "test"].copy()
    if test.empty:
        raise ValueError("Only training blocks found; finish test blocks 6-10 before test-set analysis.")
    # Keep block summaries for all phases, including practice/training feedback requested by HW2.
    blocks = summarize(frame, ["subject_id", "session", "block", "phase", "condition"])
    subject = summarize(test, ["subject_id", "condition"])
    pooled = summarize(test, ["condition"])
    group_columns = ["accuracy", "decision_rt_ms_mean", "confidence_mean", "confidence_correct", "confidence_incorrect"]
    group_records = []
    for (condition, category), rows in subject.groupby(["condition", "category"]):
        record = {"condition": condition, "category": category, "n_subjects": rows.subject_id.nunique(),
                  "n_trials": int(rows.n_trials.sum()), "n_responses": int(rows.n_responses.sum())}
        for metric in group_columns:
            record[metric+"_group_mean"] = rows[metric].mean()
            record[metric+"_between_subject_sd"] = rows[metric].std()
        group_records.append(record)
    group = pd.DataFrame(group_records)
    blocks.to_csv(output_dir / "block_summary.csv", index=False)
    subject.to_csv(output_dir / "participant_summary.csv", index=False)
    pooled.to_csv(output_dir / "pooled_trial_summary.csv", index=False)
    group.to_csv(output_dir / "group_summary.csv", index=False)
    pairs = paired_conditions(test)
    if not pairs.empty:
        pairs.to_csv(output_dir / "paired_condition_comparison.csv", index=False)
    matched = pd.DataFrame()
    if model_path is not None and model_path.exists():
        matched = compare_to_models(test, pd.read_csv(model_path))
        matched.to_csv(output_dir / "matched_model_human.csv", index=False)
    plot_humans(subject, group, matched, figure_dir)
    baseline = frame[frame.session == "baseline"]
    complete_subjects = []
    for subject_id, rows in baseline.groupby("subject_id"):
        if len(rows) == 1200 and rows.stimulus_id.nunique() == 1200 and (rows.phase == "test").sum() == 600:
            complete_subjects.append(subject_id)
    status = {"status": "real_data_analyzed", "n_subjects": frame.subject_id.nunique(),
              "complete_baseline_subjects": complete_subjects, "complete_for_submission": len(complete_subjects) >= 2,
              "n_rows": len(frame), "n_test_rows": len(test), "n_missing_choices": int(test.choice.isna().sum()),
              "n_missing_confidence": int(test.confidence.isna().sum()),
              "n_timing_bad": int((pd.to_numeric(test.get("timing_ok"), errors="coerce") == 0).sum()) if "timing_ok" in test else None,
              "rt_outliers_removed": False, "missing_responses_counted_as_errors": False,
              "group_aggregation": "unweighted mean of participant means; pooled trial summary is saved separately"}
    (output_dir / "quality.json").write_text(json.dumps(status, indent=2))
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "results/behavioral/raw")
    args = parser.parse_args()
    files = sorted(args.input_dir.glob("*.csv"))
    status = analyze(files, ROOT / "results/behavioral", ROOT / "figures", load_manifest(), ROOT / "results/model/predictions.csv")
    print(json.dumps(status, indent=2))
    print("Next: python code/update_report.py, then rebuild report/final_report.tex with XeLaTeX.")


if __name__ == "__main__":
    main()
