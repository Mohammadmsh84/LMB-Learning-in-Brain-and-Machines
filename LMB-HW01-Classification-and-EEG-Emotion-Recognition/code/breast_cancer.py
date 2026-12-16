"""Question 1: scratch classifiers, training-size study and test-only noise."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import f1_score
from classifiers import (Standardizer, squared_distances, logsumexp,
                          make_classifiers)
from common import ROOT, RESULTS, SEED, save_figure, write_json, binary_metrics
K_GRID = [1, 3, 5, 7, 9, 11, 15]
H_GRID = [0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0]
def choose_parameters(x, y, n_splits=5):
    """Re-fit scaling inside every inner fold; no test data are inspected."""
    candidates = {"KNN": K_GRID, "Parzen": H_GRID}
    scores = {name: {str(v): [] for v in values}
              for name, values in candidates.items()}
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for tr, va in cv.split(x, y):
        scaler = Standardizer().fit(x[tr])
        a, b = scaler.transform(x[tr]), scaler.transform(x[va])
        dist = squared_distances(b, a)
        classes, counts = np.unique(y[tr], return_counts=True)
        order = np.argsort(dist, axis=1, kind="stable")
        for k in K_GRID:
            if k > len(tr): continue
            votes = np.stack([(y[tr][order[:, :k]] == c).sum(1)
                              for c in classes], axis=1)
            pred = classes[votes.argmax(1)]
            scores["KNN"][str(k)].append(f1_score(y[va], pred,
                                                   average="macro"))
        for h in H_GRID:
            score = np.stack([logsumexp(-dist[:, y[tr] == c] / (2*h*h))
                              for c in classes], axis=1)
            pred = classes[score.argmax(1)]
            scores["Parzen"][str(h)].append(f1_score(y[va], pred,
                                                      average="macro"))
    means = {m: {v: float(np.mean(s)) for v, s in vals.items() if s}
             for m, vals in scores.items()}
    best = {m: max(vals, key=vals.get) for m, vals in means.items()}
    return {"k": int(best["KNN"]), "bandwidth": float(best["Parzen"]),
            "cv_mean_f1_macro": means, "n_splits": n_splits}
def fit_and_score(xtr, ytr, xte, yte, params):
    scaler = Standardizer().fit(xtr)
    train, test = scaler.transform(xtr), scaler.transform(xte)
    models = make_classifiers(params["k"], params["bandwidth"])
    metrics, preds = {}, {}
    for name, model in models.items():
        model.fit(train, ytr)
        preds[name] = model.predict(test)
        metrics[name] = binary_metrics(yte, preds[name])
    return metrics, preds, scaler, models
def run():
    RESULTS.mkdir(exist_ok=True)
    offline = ROOT / "data/breast_cancer.npz"
    if offline.exists():
        with np.load(offline) as z:
            x, y, names = z["X"], z["y"], z["feature_names"]
    else:
        data = load_breast_cancer()
        x, y, names = data.data, data.target, data.feature_names
        np.savez_compressed(offline, X=x, y=y, feature_names=names)
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.3, random_state=SEED,
                             stratify=y)
    params = choose_parameters(x[tr], y[tr])
    metrics, preds, scaler, models = fit_and_score(x[tr], y[tr], x[te],
                                                  y[te], params)
    pairs = np.random.default_rng(SEED + 1).choice(30, 6, replace=False).reshape(3, 2)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (i, j) in zip(axes, pairs):
        for c, label, color, marker in [(0, "Malignant", "#B8434C", "x"),
                                          (1, "Benign", "#176B87", "o")]:
            mask = y[te] == c
            ax.scatter(x[te][mask, i], x[te][mask, j], s=24, alpha=0.72,
                       c=color, marker=marker, label=label)
        ax.set(xlabel=names[i], ylabel=names[j])
    axes[-1].legend(fontsize=8)
    fig.tight_layout(); save_figure(fig, "q1_scatter")
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    for ax, (name, res) in zip(axes, metrics.items()):
        cm = res["confusion_matrix"]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=110)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > 65 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["M", "B"],
               yticklabels=["M", "B"], title=name, xlabel="Predicted")
    axes[0].set_ylabel("True")
    fig.tight_layout(); save_figure(fig, "q1_confusion")
    size_rows, subset_audit = [], []
    for repeat in range(10):
        rng = np.random.default_rng(SEED + 100 + repeat)
        pools = {c: rng.permutation(tr[y[tr] == c]) for c in [0, 1]}
        for fraction in [0.2, 0.4, 0.6, 0.8, 1.0]:
            chosen = np.concatenate([p[:max(1, round(len(p)*fraction))]
                                      for p in pools.values()])
            chosen = tr[np.isin(tr, chosen)]
            subparams = choose_parameters(x[chosen], y[chosen], n_splits=5)
            values, _, _, _ = fit_and_score(x[chosen], y[chosen], x[te],
                                             y[te], subparams)
            subset_audit.append({"repeat": repeat, "fraction": fraction,
                                 "indices": chosen, "k": subparams["k"],
                                 "bandwidth": subparams["bandwidth"]})
            for model, res in values.items():
                size_rows.append({"repeat": repeat, "fraction": fraction,
                                  "n_train": len(chosen), "model": model,
                                  "accuracy": res["accuracy"],
                                  "f1_macro": res["f1_macro"]})
        print(f"Q1 training-size repeat {repeat + 1}/10", flush=True)
    size = pd.DataFrame(size_rows)
    size.to_csv(RESULTS / "q1_training_size_runs.csv", index=False)
    size_summary = size.groupby(["model", "fraction", "n_train"])[
        ["accuracy", "f1_macro"]].agg(["mean", "std"]).reset_index()
    size_summary.columns = ["_".join(filter(None, c)) if isinstance(c, tuple)
                            else c for c in size_summary.columns]
    size_summary.to_csv(RESULTS / "q1_training_size_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    for name in models:
        sub = size_summary[size_summary.model == name]
        for ax, metric in zip(axes, ["accuracy", "f1_macro"]):
            ax.errorbar(sub.n_train, sub[metric + "_mean"],
                        yerr=sub[metric + "_std"], marker="o", capsize=3,
                        label=name)
            ax.set(xlabel="Training samples (out of 398)", ylabel=metric,
                   ylim=(0.75, 1.01))
    axes[-1].legend(fontsize=8); fig.tight_layout()
    save_figure(fig, "q1_training_size")
    noise_rows, noise_preds = [], []
    ranges = np.ptp(x[tr], axis=0)
    for repeat in range(20):
        z = np.random.default_rng(SEED + 500 + repeat).normal(size=x[te].shape)
        for fraction in [0.0, 0.05, 0.20]:
            test = scaler.transform(x[te] + fraction * ranges * z)
            for name, model in models.items():
                pred = model.predict(test)
                values = binary_metrics(y[te], pred)
                noise_rows.append({"repeat": repeat, "noise_fraction": fraction,
                                   "model": name, "accuracy": values["accuracy"],
                                   "f1_macro": values["f1_macro"]})
                noise_preds.append({"repeat": repeat, "noise_fraction": fraction,
                                    "model": name, "prediction": pred})
    noise = pd.DataFrame(noise_rows)
    noise.to_csv(RESULTS / "q1_noise_runs.csv", index=False)
    noise_summary = noise.groupby(["model", "noise_fraction"])[
        ["accuracy", "f1_macro"]].agg(["mean", "std"]).reset_index()
    noise_summary.columns = ["_".join(filter(None, c)) if isinstance(c, tuple)
                             else c for c in noise_summary.columns]
    noise_summary.to_csv(RESULTS / "q1_noise_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    for name in models:
        sub = noise_summary[noise_summary.model == name]
        for ax, metric in zip(axes, ["accuracy", "f1_macro"]):
            ax.errorbar(sub.noise_fraction*100, sub[metric+"_mean"],
                        yerr=sub[metric+"_std"], marker="o", capsize=3,
                        label=name)
            ax.set(xlabel="Noise SD (% of training feature range)",
                   ylabel=metric, xticks=[0, 5, 20])
    axes[-1].legend(fontsize=8); fig.tight_layout()
    save_figure(fig, "q1_noise")
    output = {"seed": SEED, "shape": x.shape,
              "class_counts": np.bincount(y), "train_indices": tr,
              "test_indices": te, "train_counts": np.bincount(y[tr]),
              "test_counts": np.bincount(y[te]), "parameters": params,
              "test_metrics": metrics, "predictions": preds,
              "feature_pairs": [{"indices": p, "names": names[p]}
                                  for p in pairs],
              "noise_sd_raw": {"0.05": ranges*.05, "0.20": ranges*.20}}
    write_json(RESULTS / "q1_results.json", output)
    write_json(RESULTS / "q1_subsets.json", subset_audit)
    write_json(RESULTS / "q1_noise_predictions.json", noise_preds)
    print(json.dumps({"Q1": metrics, "parameters": params},
                     default=lambda z: z.tolist() if hasattr(z, "tolist") else z),
          flush=True)
    return output
if __name__ == "__main__": run()