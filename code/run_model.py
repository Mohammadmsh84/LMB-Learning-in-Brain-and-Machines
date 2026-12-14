"""Extract HMAX C2, select SVM/MLP on validation only, then evaluate held-out data."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             log_loss, roc_auc_score, roc_curve)
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from common import ROOT, CATEGORIES, load_image, load_manifest, read_config, rotation_angle
from hmax import HMAX
from mlp import SoftmaxMLP

OUT = ROOT / "results/model"
FIG = ROOT / "figures"
COLORS = {"SVM": "#16697a", "MLP": "#df7f32"}


def signature(cfg, manifest):
    raw = json.dumps(cfg, sort_keys=True) + manifest.to_csv(index=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def extract_features(cfg, manifest, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    expected = signature(cfg, manifest)
    cache = ROOT / ".cache/c1" / expected[:16]
    cache.mkdir(parents=True, exist_ok=True)
    guard = OUT / "feature_signature.json"
    if guard.exists() and json.loads(guard.read_text())["signature"] != expected:
        raise RuntimeError("Configuration or manifest changed: use a new results directory, not stale features.")
    guard.write_text(json.dumps({"signature": expected}, indent=2))
    hmax = HMAX(cfg)

    def c1_for(row, condition="original"):
        path = cache / f"{row['stimulus_id']}_{condition}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                return [data[f"b{i}"] for i in range(4)]
        result = hmax.c1(load_image(row, condition, cfg))
        # A given (image, condition) is submitted once per extraction pass.
        temporary = path.with_suffix(".temporary.npz")
        np.savez_compressed(temporary, **{f"b{i}": v for i, v in enumerate(result)})
        temporary.replace(path)
        return result

    prototype_path = OUT / "hmax_prototypes.npz"
    if prototype_path.exists():
        hmax.load(prototype_path)
    else:
        print("Imprinting prototypes from fit images only...", flush=True)
        metadata = hmax.imprint(manifest[manifest.split == "fit"].to_dict("records"), c1_for)
        hmax.save(prototype_path)
        pd.DataFrame(metadata).to_csv(OUT / "prototype_sources.csv", index=False)
    all_features = {}
    elapsed = {}
    for condition in ["original", "noise", "rotation"]:
        rows = (manifest if condition == "original" else manifest[manifest.split == "test"]).to_dict("records")
        path = OUT / f"features_{condition}.npy"
        dimensions = len(cfg["patch_sizes"]) * cfg["prototypes_per_size"]
        if path.exists():
            features = np.load(path, mmap_mode="r+")
            if features.shape != (len(rows), dimensions):
                raise ValueError(f"Stale feature shape: {path}")
        else:
            features = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                                 shape=(len(rows), dimensions))
            features[:] = np.nan
            features.flush()
        missing = [i for i in range(len(rows)) if not np.isfinite(features[i]).all()]
        print(f"C2 {condition}: {len(missing)}/{len(rows)} images need processing", flush=True)
        started = time.perf_counter()

        def one(index):
            return index, hmax.c2(c1_for(rows[index], condition))

        with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
            for counter, (index, feature) in enumerate(pool.map(one, missing), 1):
                features[index] = feature
                if counter % 100 == 0:
                    features.flush()
                    print(f"  {condition}: {counter}/{len(missing)} new C2 vectors, {time.perf_counter()-started:.1f} s", flush=True)
        features.flush()
        elapsed[condition] = {"seconds_this_run": time.perf_counter()-started,
                              "images_computed_this_run": len(missing)}
        all_features[condition] = np.asarray(features).copy()
    (OUT / "extraction_timing.json").write_text(json.dumps(elapsed, indent=2))
    return all_features


def make_preprocessing(use_pca):
    steps = [("scale", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(n_components=0.95, svd_solver="full")))
    return Pipeline(steps)


def select_models(features, manifest, seed):
    fit = manifest.split.to_numpy() == "fit"
    valid = manifest.split.to_numpy() == "validation"
    xfit, xvalid = features[fit], features[valid]
    yfit, yvalid = manifest.true_label.to_numpy()[fit], manifest.true_label.to_numpy()[valid]
    models, prep_objects, selected, candidates, histories = {}, {}, [], [], []
    for representation in ["Full", "PCA95"]:
        use_pca = representation == "PCA95"
        start = time.perf_counter()
        prep = make_preprocessing(use_pca)
        xf = prep.fit_transform(xfit).astype(np.float32)
        xv = prep.transform(xvalid).astype(np.float32)
        prep_seconds = time.perf_counter() - start
        prep_objects[representation] = prep
        best_score, best_params = None, None
        for params in ParameterGrid({"kernel": ["linear", "rbf"], "C": [0.1, 1, 10], "gamma": ["scale"]}):
            classifier = SVC(**params, random_state=seed)
            start = time.perf_counter()
            classifier.fit(xf, yfit)
            seconds = time.perf_counter() - start
            accuracy = accuracy_score(yvalid, classifier.predict(xv))
            auc = roc_auc_score(yvalid, classifier.decision_function(xv))
            candidates.append({"representation": representation, "model": "SVM",
                               "params": json.dumps(params), "validation_accuracy": accuracy,
                               "validation_auc": auc, "fit_seconds": seconds})
            score = (accuracy, auc)
            if best_score is None or score > best_score:
                best_score, best_params = score, params
        # Calibration contains the full preprocessing pipeline inside each fold.
        calibrated = CalibratedClassifierCV(
            estimator=Pipeline([("preprocess", make_preprocessing(use_pca)),
                                ("svc", SVC(**best_params, random_state=seed))]),
            method="sigmoid", cv=StratifiedKFold(5, shuffle=True, random_state=seed),
            ensemble=False, n_jobs=1)
        start = time.perf_counter()
        calibrated.fit(xfit, yfit)
        seconds = time.perf_counter() - start
        models[(representation, "SVM")] = calibrated
        selected.append({"representation": representation, "model": "SVM",
                         "params": best_params, "n_features": xf.shape[1],
                         "validation_accuracy_for_selection": best_score[0],
                         "validation_auc_for_selection": best_score[1],
                         "preprocessing_seconds": prep_seconds, "final_fit_seconds": seconds,
                         "calibration": "sigmoid, 5-fold fit-only CV; preprocessing inside CV"})
        print(f"{representation} SVM selected {best_params}, validation={best_score}", flush=True)
        best_score, best_mlp, best_record = None, None, None
        for hidden in [(64,), (128,), (64, 32)]:
            for alpha in [0.001, 0.01]:
                params = {"hidden": hidden, "alpha": alpha}
                classifier = SoftmaxMLP(**params, seed=seed)
                start = time.perf_counter()
                classifier.fit(xf, yfit, xv, yvalid)
                seconds = time.perf_counter() - start
                proba = classifier.predict_proba(xv)
                accuracy = accuracy_score(yvalid, proba.argmax(axis=1))
                auc = roc_auc_score(yvalid, proba[:, 1])
                candidates.append({"representation": representation, "model": "MLP",
                                   "params": json.dumps(params), "validation_accuracy": accuracy,
                                   "validation_auc": auc, "fit_seconds": seconds,
                                   "best_epoch": classifier.best_epoch})
                score = (accuracy, auc)
                if best_score is None or score > best_score:
                    best_score, best_mlp = score, classifier
                    best_record = {"representation": representation, "model": "MLP", "params": params,
                                   "n_features": xf.shape[1],
                                   "validation_accuracy_for_selection": accuracy,
                                   "validation_auc_for_selection": auc,
                                   "best_epoch": classifier.best_epoch,
                                   "preprocessing_seconds": prep_seconds, "final_fit_seconds": seconds,
                                   "calibration": "two-logit softmax; no post-hoc calibration"}
        models[(representation, "MLP")] = best_mlp
        selected.append(best_record)
        for item in best_mlp.history:
            histories.append({"representation": representation, **item})
        print(f"{representation} MLP selected {best_record['params']}, validation={best_score}", flush=True)
        joblib.dump(prep, OUT / f"preprocess_{representation}.joblib")
        if use_pca:
            pca = prep.named_steps["pca"]
            pd.DataFrame({"component": np.arange(1, len(pca.explained_variance_ratio_)+1),
                          "explained_variance_ratio": pca.explained_variance_ratio_,
                          "cumulative_variance": np.cumsum(pca.explained_variance_ratio_)}).to_csv(OUT / "pca_variance.csv", index=False)
    pd.DataFrame(candidates).to_csv(OUT / "validation_search.csv", index=False)
    pd.DataFrame(histories).to_csv(OUT / "mlp_learning_curves.csv", index=False)
    (OUT / "selected_models.json").write_text(json.dumps(selected, indent=2))
    for (representation, name), model in models.items():
        joblib.dump(model, OUT / f"{name}_{representation}.joblib")
    return models, prep_objects


def reliability(frame):
    bins = np.linspace(0.5, 1.0, 11)
    indices = np.clip(np.digitize(frame.confidence, bins) - 1, 0, 9)
    result = []
    for i in range(10):
        rows = frame[indices == i]
        result.append({"bin_low": bins[i], "bin_high": bins[i+1], "n": len(rows),
                       "mean_confidence": rows.confidence.mean(), "accuracy": rows.correct.mean()})
    return pd.DataFrame(result)


def wilson(correct, total):
    z = 1.959963984540054
    p = correct / total
    denominator = 1 + z*z/total
    center = (p+z*z/(2*total))/denominator
    radius = z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
    return center-radius, center+radius


def evaluate(models, preps, all_features, manifest, cfg):
    tests = manifest[manifest.split == "test"].reset_index(drop=True)
    predictions, summaries, categories, reliability_rows, inference = [], [], [], [], []
    for (representation, name), model in models.items():
        for condition, features in all_features.items():
            features = features[manifest.split.to_numpy() == "test"] if condition == "original" else features
            start = time.perf_counter()
            x = preps[representation].transform(features) if name == "MLP" else features
            probability = model.predict_proba(x)
            seconds = time.perf_counter() - start
            prediction = probability.argmax(axis=1)
            confidence = probability.max(axis=1)
            frame = tests[["stimulus_id", "true_label", "category", "relative_path"]].copy()
            frame["representation"], frame["model"], frame["condition"] = representation, name, condition
            frame["predicted_label"] = prediction
            frame["p_non_animal"], frame["p_animal"] = probability[:, 0], probability[:, 1]
            frame["confidence"] = confidence
            frame["margin"] = np.abs(probability[:, 1] - probability[:, 0])
            frame["correct"] = (prediction == tests.true_label.to_numpy()).astype(int)
            frame["rotation_degrees"] = [rotation_angle(s, cfg) for s in frame.stimulus_id] if condition == "rotation" else 0.0
            frame["noise_sd"] = cfg["noise_sd"] if condition == "noise" else 0.0
            predictions.append(frame)
            lo, hi = wilson(frame.correct.sum(), len(frame))
            rel = reliability(frame)
            ece = np.nansum(rel.n / len(frame) * np.abs(rel.mean_confidence - rel.accuracy))
            summaries.append({"representation": representation, "model": name, "condition": condition,
                              "n": len(frame), "accuracy": frame.correct.mean(), "accuracy_ci_low": lo,
                              "accuracy_ci_high": hi, "auc": roc_auc_score(frame.true_label, frame.p_animal),
                              "brier": brier_score_loss(frame.true_label, frame.p_animal),
                              "log_loss": log_loss(frame.true_label, probability, labels=[0, 1]),
                              "ece": ece, "confidence_mean": frame.confidence.mean(),
                              "confidence_sd": frame.confidence.std(ddof=1),
                              "confidence_correct": frame.loc[frame.correct == 1, "confidence"].mean(),
                              "confidence_incorrect": frame.loc[frame.correct == 0, "confidence"].mean(),
                              "inference_seconds": seconds})
            for category in ["All"] + CATEGORIES:
                selected = frame if category == "All" else frame[frame.category == category]
                categories.append({"representation": representation, "model": name, "condition": condition,
                                   "category": category, "n": len(selected), "n_correct": int(selected.correct.sum()),
                                   "accuracy": selected.correct.mean(), "confidence_mean": selected.confidence.mean(),
                                   "confidence_sd": selected.confidence.std(ddof=1)})
            rel["representation"], rel["model"], rel["condition"] = representation, name, condition
            reliability_rows.append(rel)
            print(f"TEST {representation} {name} {condition}: accuracy={frame.correct.mean():.4f}, AUC={summaries[-1]['auc']:.4f}", flush=True)
    prediction = pd.concat(predictions, ignore_index=True)
    prediction.to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(summaries).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(categories).to_csv(OUT / "category_metrics.csv", index=False)
    pd.concat(reliability_rows, ignore_index=True).to_csv(OUT / "reliability.csv", index=False)
    return prediction


def plot_results(prediction, manifest, cfg):
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.bbox": "tight"})
    for representation in ["Full", "PCA95"]:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for ax, condition in zip(axes, ["original", "noise", "rotation"]):
            for name in ["SVM", "MLP"]:
                f = prediction[(prediction.representation == representation) & (prediction.model == name) & (prediction.condition == condition)]
                fpr, tpr, _ = roc_curve(f.true_label, f.p_animal)
                ax.plot(fpr, tpr, color=COLORS[name], label=f"{name}: AUC={roc_auc_score(f.true_label, f.p_animal):.3f}")
            ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=0.8)
            ax.set(xlabel="False positive rate", ylabel="True positive rate", title=condition.capitalize())
            ax.legend(loc="lower right", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG / f"roc_{representation}.png")
        plt.close(fig)
        fig, axes = plt.subplots(2, 3, figsize=(11, 6))
        for j, condition in enumerate(["original", "noise", "rotation"]):
            for i, name in enumerate(["SVM", "MLP"]):
                f = prediction[(prediction.representation == representation) & (prediction.model == name) & (prediction.condition == condition)]
                matrix = confusion_matrix(f.true_label, f.predicted_label, labels=[0, 1])
                ax = axes[i, j]
                ax.imshow(matrix, cmap="Blues", vmin=0, vmax=300)
                for r in range(2):
                    for c in range(2):
                        ax.text(c, r, str(matrix[r, c]), ha="center", va="center", color="white" if matrix[r, c] > 170 else "black", fontsize=14)
                ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Non-animal", "Animal"],
                       yticklabels=["Non-animal", "Animal"], xlabel="Predicted", ylabel="True",
                       title=f"{name} / {condition}")
        fig.tight_layout()
        fig.savefig(FIG / f"confusion_{representation}.png")
        plt.close(fig)
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey="row")
        for col, condition in enumerate(["original", "noise", "rotation"]):
            for name, shift in [("SVM", -0.18), ("MLP", 0.18)]:
                f = prediction[(prediction.representation == representation) & (prediction.model == name) & (prediction.condition == condition)]
                grouped = f.groupby("category").agg(accuracy=("correct", "mean"), confidence=("confidence", "mean")).reindex(CATEGORIES)
                for row, metric in enumerate(["accuracy", "confidence"]):
                    axes[row, col].bar(np.arange(4)+shift, grouped[metric], width=0.36, color=COLORS[name], label=name)
                    axes[row, col].set(xticks=np.arange(4), xticklabels=["Head", "Near", "Middle", "Far"], ylim=(0, 1), ylabel=metric.capitalize())
            axes[0, col].set_title(condition.capitalize())
            axes[0, col].legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG / f"category_{representation}.png")
        plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        for ax, condition in zip(axes, ["original", "noise", "rotation"]):
            for name in ["SVM", "MLP"]:
                f = prediction[(prediction.representation == representation) & (prediction.model == name) & (prediction.condition == condition)]
                rel = reliability(f).dropna()
                ax.plot(rel.mean_confidence, rel.accuracy, "o-", label=name, color=COLORS[name])
            ax.plot([0.5, 1], [0.5, 1], "--", color="gray")
            ax.set(xlim=(0.5, 1), ylim=(0, 1), title=condition.capitalize(), xlabel="Predicted confidence", ylabel="Empirical accuracy")
            ax.legend()
        fig.tight_layout()
        fig.savefig(FIG / f"reliability_{representation}.png")
        plt.close(fig)
    pca = pd.read_csv(OUT / "pca_variance.csv")
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    ax.plot(pca.component, pca.cumulative_variance, color=COLORS["SVM"])
    ax.axhline(0.95, linestyle="--", color=COLORS["MLP"], label="95% variance")
    ax.set(xlabel="Retained components (fit split only)", ylabel="Cumulative explained variance", ylim=(0, 1.01))
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "pca_variance.png")
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for row, label in enumerate([1, 0]):
        for col, category in enumerate(CATEGORIES):
            item = manifest[(manifest.true_label == label) & (manifest.category == category)].iloc[0]
            axes[row, col].imshow(load_image(item), cmap="gray", vmin=0, vmax=1)
            axes[row, col].set_title(("Animal / " if label else "Non-animal / ") + category, fontsize=9)
            axes[row, col].axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "stimulus_examples.png")
    plt.close(fig)
    example = manifest[manifest.split == "test"].iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for ax, condition in zip(axes, ["original", "noise", "rotation"]):
        ax.imshow(load_image(example, condition, cfg), cmap="gray", vmin=0, vmax=1)
        ax.set_title(condition)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "transform_examples.png")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    condition_colors = {"original": "#16697a", "noise": "#df7f32", "rotation": "#8d5ea6"}
    for i, representation in enumerate(["Full", "PCA95"]):
        for j, name in enumerate(["SVM", "MLP"]):
            ax = axes[i, j]
            for condition in ["original", "noise", "rotation"]:
                f = prediction[(prediction.representation == representation) & (prediction.model == name) & (prediction.condition == condition)]
                grouped = f.groupby("category").agg(accuracy=("correct", "mean"), confidence=("confidence", "mean")).reindex(CATEGORIES)
                ax.scatter(grouped.confidence, grouped.accuracy, color=condition_colors[condition], label=condition)
                for category, row in grouped.iterrows():
                    ax.annotate(category.split("-")[0], (row.confidence, row.accuracy), fontsize=7, xytext=(3, 3), textcoords="offset points")
            ax.plot([0.5, 1], [0.5, 1], "--", color="gray", alpha=0.5)
            ax.set(title=f"{representation} / {name}", xlim=(0.5, 1), ylim=(0.3, 1), xlabel="Mean model confidence", ylabel="Accuracy")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "confidence_accuracy.png")
    plt.close(fig)
    hmax = HMAX(cfg)
    hmax.load(OUT / "hmax_prototypes.npz")
    image = load_image(manifest[manifest.split == "fit"].iloc[0])
    simple = hmax.s1(image)
    complex_maps = hmax.c1(image)
    patch_size = cfg["patch_sizes"][0]
    patches = hmax.patches(complex_maps[0], patch_size)
    prototype = hmax.prototypes[patch_size][0]
    d2 = np.maximum(np.sum((patches-prototype)**2, axis=1), 0)
    s2 = np.exp(-d2/(2*cfg["rbf_sigma"]**2)).reshape(complex_maps[0].shape[1]-patch_size+1,
                                                  complex_maps[0].shape[2]-patch_size+1)
    with threadpool_limits(limits=1):
        c2 = hmax.c2(complex_maps)
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.8))
    for ax, data, title in zip(axes[:4], [image, simple[0][0], complex_maps[0][0], s2],
                               ["Input", "S1 (one filter)", "C1 (one band/channel)", "S2 (one prototype/band)"]):
        ax.imshow(data, cmap="gray")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    axes[4].plot(c2, linewidth=0.7, color=COLORS["SVM"])
    axes[4].set(title="C2 (256 features)", xlabel="Prototype index", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(FIG / "hmax_stages.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()
    cfg, manifest = read_config(), load_manifest()
    if args.plots_only:
        plot_results(pd.read_csv(OUT / "predictions.csv"), manifest, cfg)
        return
    start = time.perf_counter()
    features = extract_features(cfg, manifest, args.workers)
    with threadpool_limits(limits=1):
        models, preprocessing = select_models(features["original"], manifest, cfg["seed"])
        prediction = evaluate(models, preprocessing, features, manifest, cfg)
        plot_results(prediction, manifest, cfg)
    provenance = {"python": platform.python_version(), "platform": platform.platform(),
                  "numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                  "seed": cfg["seed"], "total_seconds_this_run": time.perf_counter()-start,
                  "fit_n": 480, "validation_n": 120, "test_n": 600,
                  "test_used_for_selection": False, "human_data_generated": False,
                  "implementation": "independent four-stage HMAX alternative, 256 C2 dimensions"}
    (OUT / "run_provenance.json").write_text(json.dumps(provenance, indent=2))
    print("Model analysis complete. Behavioral results still require real participants.", flush=True)


if __name__ == "__main__":
    main()
