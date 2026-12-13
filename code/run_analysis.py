"""Reproduce the LMB Homework 3 analysis and report figures."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat, savemat
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

import figures
from clustering import batch_som, cut_ward, dbscan, gmm_em, kmeans, order_labels, ward_tree
from metrics import cluster_metrics
from stimuli import stimulus_analysis


SEED = 402101996
ROOT = Path(__file__).resolve().parents[1]
METHODS = ("K-Means", "Ward", "SOM", "DBSCAN", "GMM-EM")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def extract_waveforms(data):
    fs = float(data["fs"].item())
    raw = data["rawSig"].ravel()
    events = data["events"]
    sos = butter(4, [250, 3000], fs=fs, btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos, raw)
    mean, std = float(filtered.mean()), float(filtered.std())
    normalized = (filtered - mean) / std
    gap = int(np.ceil(fs / 1000))
    threshold = 3 * normalized.std()
    peaks = find_peaks(normalized, height=threshold, distance=gap)[0]
    offsets = np.arange(-15, 15)
    usable = peaks[(peaks + offsets[0] >= 0) & (peaks + offsets[-1] < len(raw))]
    waveforms = normalized[usable[:, None] + offsets]
    preprocessing = {
        "sample_count": len(raw), "sample_rate_hz": fs, "duration_s": len(raw) / fs,
        "filter_corners_hz": [250, 3000], "butterworth_prototype_order": 4,
        "filtered_mean": mean, "filtered_std": std, "normalization_mean": float(normalized.mean()),
        "normalization_variance": float(normalized.var()), "height_z": float(threshold),
        "min_peak_distance_samples": gap, "detected_peaks": len(peaks),
        "boundary_exclusions": len(peaks) - len(usable), "extract_offsets": offsets.tolist(),
        "max_normalized_peak": float(normalized[usable].max()),
        "events": len(events),
        "event_counts": {int(i): int(np.count_nonzero(events[:, 1] == i)) for i in [1, 2, 3]},
    }
    return raw, normalized, waveforms, usable, fs, events, offsets, preprocessing


def project_pca(waveforms):
    mean = waveforms.mean(axis=0)
    centered = waveforms - mean
    _, singular, loadings = np.linalg.svd(centered, full_matrices=False)
    pivot = np.argmax(np.abs(loadings), axis=1)
    loadings *= np.sign(loadings[np.arange(len(loadings)), pivot])[:, None]
    fractions = singular**2 / (singular @ singular)
    return centered @ loadings[:2].T, fractions, mean, loadings


def scan_dbscan(scores, distances):
    tree = cKDTree(scores)
    base = float(np.quantile(tree.query(scores, k=10)[0][:, -1], 0.90))
    scans = []
    eligible = []
    fallback = []
    for min_pts in (5, 10, 20, 30):
        for factor in (0.25, 0.4, 0.55, 0.75, 1.0, 1.3, 1.75, 2.5):
            eps = base * factor
            started = perf_counter()
            labels = order_labels(dbscan(scores, eps, min_pts, tree))
            elapsed = perf_counter() - started
            metrics = cluster_metrics(scores, labels, distances)
            row = {"eps": eps, "factor": factor, "min_pts": min_pts, **metrics, "runtime_s": elapsed}
            scans.append(row)
            if row["silhouette"] is not None:
                entry = row["silhouette"] * row["coverage"], row, labels
                fallback.append(entry)
                if row["coverage"] >= 0.75 and min(row["sizes"]) >= 0.01 * len(scores):
                    eligible.append(entry)
    _, selected, labels = max(eligible or fallback, key=lambda entry: entry[0])
    return scans, selected, labels, base, bool(eligible)


def analyze_dataset(name, title, waveforms, out, plot_folder):
    scores, fractions, pca_mean, loadings = project_pca(waveforms)
    distances = cdist(scores, scores).astype(np.float32)
    total_ss = float(np.sum((scores - scores.mean(axis=0)) ** 2))
    k_sweep = []
    models, diagnostics, baseline = {}, {}, {}
    for k in range(2, 9):
        started = perf_counter()
        labels, centers, inertia = kmeans(scores, k, np.random.default_rng(SEED + k))
        elapsed = perf_counter() - started
        labels = order_labels(labels)
        row = {
            "k": k, "inertia": inertia, "inertia_fraction": inertia / total_ss,
            **cluster_metrics(scores, labels, distances), "runtime_s": elapsed,
        }
        k_sweep.append(row)
        if k == 3:
            models["K-Means"] = labels
            diagnostics["K-Means"] = elapsed
            baseline["K-Means"] = row
    started = perf_counter()
    models["Ward"] = order_labels(cut_ward(ward_tree(scores), 3))
    diagnostics["Ward"] = perf_counter() - started
    started = perf_counter()
    models["SOM"] = order_labels(batch_som(scores, 3))
    diagnostics["SOM"] = perf_counter() - started
    db_sweep, db_selected, models["DBSCAN"], db_base, used_constraints = scan_dbscan(scores, distances)
    diagnostics["DBSCAN"] = db_selected["runtime_s"]
    baseline["DBSCAN"] = db_selected
    started = perf_counter()
    mixture_labels, log_likelihood, iterations = gmm_em(scores, 3, np.random.default_rng(SEED))
    diagnostics["GMM-EM"] = perf_counter() - started
    models["GMM-EM"] = order_labels(mixture_labels)
    metrics = []
    matched_metrics = []
    db_mask = models["DBSCAN"] >= 0
    for method in METHODS:
        labels = models[method]
        scoring = baseline.get(method)
        if scoring is None:
            scoring = cluster_metrics(scores, labels, distances)
        columns = ("clusters", "assigned", "coverage", "sizes", "silhouette", "davies_bouldin", "calinski_harabasz")
        metrics.append({"method": method, **{key: scoring[key] for key in columns}, "runtime_s": diagnostics[method]})
        matching = cluster_metrics(scores, np.where(db_mask, labels, -1), distances)
        matched_metrics.append({"method": method, **matching})

    figures.cluster_plot(scores, fractions, models, plot_folder, name)
    save_csv(out / f"{name}_metrics.csv", metrics)
    save_csv(out / f"{name}_dbscan_matched_metrics.csv", matched_metrics)
    save_csv(out / f"{name}_kmeans_sweep.csv", k_sweep)
    save_csv(out / f"{name}_dbscan_sweep.csv", db_sweep)
    np.savez_compressed(
        out / f"{name}_arrays.npz", waveforms=waveforms, scores=scores, fractions=fractions,
        pca_mean=pca_mean, pca_loadings=loadings,
        **{method.lower().replace("-", "_"): labels for method, labels in models.items()},
    )
    result = {
        "shape": list(waveforms.shape), "explained_fractions": fractions.tolist(),
        "metrics": metrics, "dbscan_matched_metrics": matched_metrics,
        "kmeans_sweep": k_sweep, "dbscan_sweep": db_sweep, "dbscan_selected": db_selected,
        "dbscan_scale": db_base, "dbscan_used_constraints": used_constraints,
        "gmm_log_likelihood": log_likelihood, "gmm_iterations": iterations,
    }
    return result, scores, fractions, models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--figures", type=Path, default=ROOT / "report" / "figures")
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    raw, normalized, zebra, peaks, fs, events, offsets, prep = extract_waveforms(
        loadmat(args.data / "zebra_finch_data.mat")
    )
    spikes = loadmat(args.data / "spikes.mat")["Spikes"].T
    figures.prep_plot(raw, normalized, peaks, fs, args.figures)
    del raw, normalized
    np.save(args.results / "zebra_waveforms.npy", zebra)
    savemat(args.results / "zebra_waveforms.mat", {
        "Waveforms": zebra, "PeakSamplesZeroBased": peaks[:, None], "PeakSamplesOneBased": peaks[:, None] + 1,
        "PeakTimes_s": peaks[:, None] / fs, "WaveformOffsets": offsets[None, :], "fs": fs
    }, do_compression=True)

    result = {"seed": SEED, "preprocessing": prep, "datasets": {}}
    displays, wave_displays = [], []
    figures_kmeans, figures_dbscan = {}, {}
    for name, title, waveforms in (("zebra", "Zebra finch", zebra), ("spikes", "Spikes.mat", spikes)):
        analyzed, scores, fractions, models = analyze_dataset(name, title, waveforms, args.results, args.figures)
        result["datasets"][name] = analyzed
        displays.append((title, scores, fractions))
        figures_kmeans[title] = analyzed["kmeans_sweep"]
        figures_dbscan[title] = analyzed["dbscan_sweep"]
        x = offsets * 1000 / fs if name == "zebra" else np.arange(60)
        x_axis = "Time from peak (ms)" if name == "zebra" else "Sample index"
        y_axis = "Amplitude (z)" if name == "zebra" else "Amplitude"
        wave_displays.append((title, waveforms, models["K-Means"], x, x_axis, y_axis))
        labels = [{"index": int(index + 1), "pc1": float(row[0]), "pc2": float(row[1]),
                   **{method: int(ids[index]) for method, ids in models.items()}}
                  for index, row in enumerate(scores)]
        if name == "zebra":
            for entry, sample in zip(labels, peaks):
                entry.update(peak_sample_zero_based=int(sample), time_s=float(sample / fs))
            summaries, tests, trials, grid, histograms, interactions = stimulus_analysis(
                peaks / fs, models["K-Means"], events, prep["duration_s"]
            )
            result["stimulus_summaries"] = summaries
            result["stimulus_tests"] = tests
            result["stimulus_cluster_interaction"] = interactions
            save_csv(args.results / "stimulus_trials.csv", trials)
            save_csv(args.results / "stimulus_summaries.csv", result["stimulus_summaries"])
            save_csv(args.results / "stimulus_tests.csv", tests)
            save_csv(args.results / "stimulus_cluster_interaction.csv", interactions)
            hist_rows = [
                {"cluster": cluster, "stimulus": name, "start_s": float(start), "end_s": float(end), "rate_hz": float(rate)}
                for (cluster, name), rates in histograms.items()
                for start, end, rate in zip(grid[:-1], grid[1:], rates)
            ]
            save_csv(args.results / "stimulus_psth.csv", hist_rows)
            figures.stimulus_plot(result["stimulus_summaries"], grid, histograms, args.figures)
        save_csv(args.results / f"{name}_labels.csv", labels)
        print(f"{title}: {waveforms.shape[0]} waveforms", flush=True)

    figures.pca_plot(displays, args.figures)
    figures.waveforms_plot(wave_displays, args.figures)
    figures.kmeans_plot(figures_kmeans, args.figures)
    figures.dbscan_plot(figures_dbscan, args.figures)
    (args.results / "analysis_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Results: {args.results}\nFigures: {args.figures}", flush=True)


if __name__ == "__main__":
    main()
