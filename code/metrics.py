"""Internal clustering metrics on the native PCA scale."""

import numpy as np
from scipy.spatial.distance import cdist


def cluster_metrics(points, labels, distances):
    """Score only assigned observations, with exact silhouette distances."""
    indices = np.flatnonzero(labels >= 0)
    groups, membership, sizes = np.unique(labels[indices], return_inverse=True, return_counts=True)
    n, k = len(indices), len(groups)
    result = {
        "clusters": k,
        "assigned": n,
        "coverage": n / len(labels),
        "sizes": sizes.tolist(),
        "silhouette": None,
        "davies_bouldin": None,
        "calinski_harabasz": None,
    }
    if not 2 <= k < n:
        return result

    selected = points[indices]
    one_hot = (membership[:, None] == np.arange(k)).astype(distances.dtype)
    means = (one_hot.T @ selected) / sizes[:, None]
    radii = np.linalg.norm(selected - means[membership], axis=1)
    scatter = (one_hot.T @ radii) / sizes
    between_centers = cdist(means, means)
    np.fill_diagonal(between_centers, np.inf)
    ratio = (scatter[:, None] + scatter[None, :]) / between_centers
    between = np.sum(sizes * np.sum((means - selected.mean(axis=0)) ** 2, axis=1))
    within = radii @ radii
    silhouette = np.empty(n)
    all_assigned = n == len(labels)
    for start in range(0, n, 512):
        end = min(start + 512, n)
        rows = np.arange(start, end)
        block = distances[start:end] if all_assigned else distances[np.ix_(indices[rows], indices)]
        sums = block @ one_hot
        own = membership[rows]
        same_size = sizes[own]
        a = sums[np.arange(len(rows)), own] / np.maximum(same_size - 1, 1)
        averages = sums / sizes
        averages[np.arange(len(rows)), own] = np.inf
        b = averages.min(axis=1)
        silhouette[rows] = np.divide(
            b - a, np.maximum(a, b), out=np.zeros_like(b), where=(same_size > 1) & (np.maximum(a, b) > 0)
        )

    result.update(
        silhouette=float(silhouette.mean()),
        davies_bouldin=float(ratio.max(axis=1).mean()),
        calinski_harabasz=float((between / (k - 1)) / (within / (n - k))),
    )
    return result
