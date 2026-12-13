"""Trial-level firing-rate summaries, permutation tests, and aligned rates."""

import numpy as np


STIMULI = {1: "BOS", 2: "Tones", 3: "White Noise"}


def holm(p_values):
    values = np.asarray(p_values)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate((len(values) - np.arange(len(values))) * values[order]))
    return adjusted


def cluster_interaction(changes, design, shuffled):
    """Test whether paired cluster rate contrasts vary by stimulus type."""
    centered = changes - changes.mean(axis=1, keepdims=True)
    grand_mean = centered.mean(axis=0)
    group_sizes = design.sum(axis=0)
    means = design.T @ centered / group_sizes[:, None]
    observed = np.sum(group_sizes[:, None] * (means - grand_mean) ** 2)
    permuted_means = np.einsum("pti,tc->pic", shuffled, centered) / group_sizes[None, :, None]
    permuted = np.sum(group_sizes[None, :, None] * (permuted_means - grand_mean) ** 2, axis=(1, 2))
    total = np.sum((centered - grand_mean) ** 2)
    return {
        "trials": len(changes),
        "clusters": changes.shape[1],
        "p": float((1 + np.count_nonzero(permuted >= observed - 1e-10)) / (len(shuffled) + 1)),
        "eta_squared": float(observed / total) if total > 0 else 0.0,
    }


def stimulus_analysis(times, labels, events, duration, seed=402101996):
    onsets = events[:, 0] / 1000
    kinds = events[:, 1].astype(int)
    rng = np.random.default_rng(seed)
    groups = np.unique(labels)
    groups = groups[groups > 0]
    windows = (0.5, 1.0, 1.5)
    summaries, tests, trials, interactions = [], [], [], []
    grid = np.linspace(-1, 1, 21)
    histograms = {}
    for window in windows:
        include = (onsets - window >= 0) & (onsets + window <= duration)
        trial_times, trial_kinds = onsets[include], kinds[include]
        indices = np.flatnonzero(include)
        design = trial_kinds[:, None] == np.array(list(STIMULI))
        shuffled = design[np.argsort(rng.random((9999, len(trial_kinds))), axis=1)].astype(float)
        group_sizes = design.sum(axis=0)
        current_tests, cluster_changes = [], []
        for cluster in groups:
            cluster_times = np.sort(times[labels == cluster])
            left, middle, right = np.searchsorted(
                cluster_times, [trial_times - window, trial_times, trial_times + window]
            )
            pre = (middle - left) / window
            post = (right - middle) / window
            delta = post - pre
            cluster_changes.append(delta)
            grand_mean = delta.mean()
            total_ss = np.sum((delta - grand_mean) ** 2)
            observed = np.sum(group_sizes * ((design.T @ delta) / group_sizes - grand_mean) ** 2)
            permuted_means = np.einsum("pti,t->pi", shuffled, delta) / group_sizes
            permuted = np.sum(group_sizes * (permuted_means - grand_mean) ** 2, axis=1)
            p_value = (1 + np.count_nonzero(permuted >= observed - 1e-10)) / (len(shuffled) + 1)
            current_tests.append({
                "window_s": window, "cluster": int(cluster), "p": float(p_value),
                "eta_squared": float(observed / total_ss) if total_ss > 0 else 0.0,
            })

            for index, kind, before, after in zip(indices, trial_kinds, pre, post):
                trials.append({
                    "window_s": window, "event": int(index + 1), "onset_s": float(onsets[index]),
                    "stimulus": STIMULI[kind], "cluster": int(cluster), "pre_hz": float(before),
                    "post_hz": float(after), "change_hz": float(after - before),
                })

            for kind, name in STIMULI.items():
                mask = trial_kinds == kind
                changes = delta[mask]
                bootstrap = rng.choice(changes, size=(10000, len(changes)), replace=True).mean(axis=1)
                low, high = np.quantile(bootstrap, [0.025, 0.975])
                summaries.append({
                    "window_s": window, "cluster": int(cluster), "stimulus": name,
                    "trials": int(mask.sum()), "pre_hz": float(pre[mask].mean()),
                    "post_hz": float(post[mask].mean()), "change_hz": float(changes.mean()),
                    "ci_low": float(low), "ci_high": float(high),
                })
                if window == 1.0:
                    boundaries = trial_times[mask, None] + grid
                    bins = np.diff(np.searchsorted(cluster_times, boundaries), axis=1)
                    histograms[int(cluster), name] = bins.mean(axis=0) / np.diff(grid)
        for test, adjusted in zip(current_tests, holm([row["p"] for row in current_tests])):
            test["p_holm"] = float(adjusted)
        tests.extend(current_tests)
        comparison = cluster_interaction(np.column_stack(cluster_changes), design, shuffled)
        interactions.append({"window_s": window, **comparison})
    for test, adjusted in zip(tests, holm([row["p"] for row in tests])):
        test["p_holm_all_windows"] = float(adjusted)
    for test, adjusted in zip(interactions, holm([row["p"] for row in interactions])):
        test["p_holm_across_windows"] = float(adjusted)
    return summaries, tests, trials, grid, histograms, interactions
