"""Generate compact, publication-ready PDF figures from analysis outputs."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#B57A00", "#56B4E9")
INK = "#263346"
GRID = "#DCE4EC"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#B1BDCA",
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "grid.color": GRID, "grid.linewidth": 0.55, "axes.axisbelow": True,
    "xtick.color": INK, "ytick.color": INK, "legend.frameon": False,
})


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf", dpi=210)
    plt.close(fig)


def prep_plot(signal, normalized, peaks, fs, folder):
    start, stop = 0, int(0.18 * fs)
    milliseconds = 1000 * np.arange(start, stop) / fs
    selected = peaks[(peaks >= start) & (peaks < stop)]
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 3.5), sharex=True, layout="constrained")
    axes[0].plot(milliseconds, signal[start:stop], color="#58718C", lw=0.8)
    axes[0].set(title="A  Raw recording", ylabel="Raw amplitude")
    axes[1].plot(milliseconds, normalized[start:stop], color=COLORS[0], lw=0.8)
    axes[1].axhline(3, color=COLORS[1], lw=0.9, ls="--", label="Detection threshold")
    axes[1].scatter(1000 * selected / fs, normalized[selected], s=21, color=COLORS[1],
                    zorder=3, label="Detected peak")
    axes[1].set(title="B  Band-pass filtered and normalized", xlabel="Time (ms)", ylabel="Amplitude (z)")
    axes[1].legend(loc="lower right", fontsize=8)
    for ax in axes:
        ax.grid(axis="y")
    save(fig, folder, "preprocessing")


def scatter(ax, scores, fractions, labels=None):
    if labels is None:
        ax.scatter(*scores.T, s=6, c="#417498", alpha=0.43, linewidths=0, rasterized=True)
    else:
        for index, group in enumerate(np.unique(labels)):
            selected = scores[labels == group]
            style = dict(c="#A7B1BC", marker="x", s=8, linewidths=0.4) if group == -1 else dict(
                c=COLORS[(group - 1) % len(COLORS)], marker="o", s=7, linewidths=0
            )
            name = "Noise" if group == -1 else f"C{group}"
            ax.scatter(*selected.T, label=f"{name} ({len(selected)})",
                       alpha=0.58, rasterized=True, **style)
    ax.set(xlabel=f"PC 1 ({100 * fractions[0]:.1f}%)", ylabel=f"PC 2 ({100 * fractions[1]:.1f}%)")
    ax.grid()


def pca_plot(datasets, folder):
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.0), layout="constrained")
    for ax, (title, scores, fractions) in zip(axs, datasets):
        scatter(ax, scores, fractions)
        ax.set_title(f"{title}  |  n = {len(scores):,}", loc="left")
    save(fig, folder, "pca_unlabelled")


def cluster_plot(scores, fractions, models, folder, name):
    fig, axs = plt.subplots(3, 2, figsize=(7.1, 6.7), sharex=True, sharey=True, layout="constrained")
    axs = axs.ravel()
    scatter(axs[0], scores, fractions)
    axs[0].set_title("A  Before clustering", loc="left")
    for panel, ax, (method, labels) in zip("BCDEF", axs[1:], models.items()):
        scatter(ax, scores, fractions, labels)
        ax.set_title(f"{panel}  {method}", loc="left")
        ax.legend(loc="upper left", fontsize=6.6, handletextpad=0.25, borderaxespad=0.25)
    for index, ax in enumerate(axs):
        if index < 4:
            ax.set_xlabel("")
        if index % 2:
            ax.set_ylabel("")
    save(fig, folder, f"{name}_clusters")


def waveforms_plot(datasets, folder):
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.2), layout="constrained")
    for ax, (name, waveforms, labels, x, x_label, y_label) in zip(axs, datasets):
        for group in np.unique(labels):
            waves = waveforms[labels == group]
            mean, std = waves.mean(axis=0), waves.std(axis=0)
            color = COLORS[(group - 1) % len(COLORS)]
            ax.plot(x, mean, c=color, lw=1.65, label=f"C{group} ({len(waves)})")
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.14, linewidth=0)
        ax.set(title=name, xlabel=x_label, ylabel=y_label)
        ax.grid(axis="y")
        ax.legend(loc="upper left", fontsize=7)
    save(fig, folder, "mean_waveforms")


def kmeans_plot(sweeps, folder):
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.7), layout="constrained")
    settings = (
        ("inertia_fraction", "Within-cluster SSE / total SS"),
        ("silhouette", "Silhouette ↑"),
        ("davies_bouldin", "Davies–Bouldin ↓"),
        ("calinski_harabasz", "Calinski–Harabasz ↑"),
    )
    for ax, (key, label) in zip(axes.ravel(), settings):
        for color, (name, rows) in zip(COLORS, sweeps.items()):
            ax.plot([row["k"] for row in rows], [row[key] for row in rows],
                    "-o", lw=1.3, ms=3.1, c=color, label=name)
        ax.set(xlabel="Number of clusters (k)", ylabel=label)
        ax.grid(axis="y")
    axes[0, 0].legend(fontsize=8)
    save(fig, folder, "kmeans_sweep")


def dbscan_plot(sweeps, folder):
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.7), layout="constrained")
    for row, (name, samples) in enumerate(sweeps.items()):
        for color, min_pts in zip(COLORS, sorted({entry["min_pts"] for entry in samples})):
            subset = [entry for entry in samples if entry["min_pts"] == min_pts]
            epsilons = [entry["eps"] for entry in subset]
            axes[row, 0].plot(epsilons, [entry["clusters"] for entry in subset], "-o",
                              lw=1.2, ms=3, c=color, label=str(min_pts))
            axes[row, 1].plot(epsilons, [100 * (1 - entry["coverage"]) for entry in subset], "-o",
                              lw=1.2, ms=3, c=color)
        for ax, column in zip(axes[row], ("Clusters", "Noise (%)")):
            ax.set(xlabel="Epsilon (PCA units)", ylabel=column, title=name)
            ax.set_xscale("log")
            ax.grid(axis="y")
    axes[0, 0].legend(title="minPts", fontsize=7, ncol=2)
    save(fig, folder, "dbscan_sweep")


def stimulus_plot(summaries, grid, histograms, folder):
    rows = [row for row in summaries if row["window_s"] == 1.0]
    clusters = sorted({row["cluster"] for row in rows})
    classes = ("BOS", "Tones", "White Noise")
    fig, axes = plt.subplots(len(clusters), 2, figsize=(7.1, 5.7), layout="constrained", squeeze=False)
    for group, (hist, effects) in zip(clusters, axes):
        for index, name in enumerate(classes):
            color = COLORS[index]
            hist.stairs(histograms[group, name], grid, lw=1.25, color=color, label=name)
            r = next(row for row in rows if row["cluster"] == group and row["stimulus"] == name)
            effects.errorbar(
                index, r["change_hz"], yerr=[[r["change_hz"] - r["ci_low"]],
                                            [r["ci_high"] - r["change_hz"]]],
                fmt="o", ms=4, capsize=3, color=color,
            )
        hist.axvline(0, c="#8391A1", lw=0.9, ls="--")
        effects.axhline(0, c="#8391A1", lw=0.9, ls="--")
        effects.set_xticks(range(len(classes)), classes)
        hist.set(ylabel=f"C{group} rate (Hz)")
        effects.set(ylabel="Post − pre (Hz)")
        hist.grid(axis="y")
        effects.grid(axis="y")
    axes[0, 0].set_title("A  Onset-aligned rates, 100 ms bins", loc="left")
    axes[0, 1].set_title("B  Trial change, 95% bootstrap CI", loc="left")
    axes[0, 0].legend(fontsize=7)
    axes[-1, 0].set_xlabel("Time from stimulus onset (s)")
    save(fig, folder, "stimulus_analysis")
