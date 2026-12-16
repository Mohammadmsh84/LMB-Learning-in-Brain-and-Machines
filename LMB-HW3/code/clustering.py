"""Five clustering algorithms implemented with numerical and spatial primitives."""

from collections import deque

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import logsumexp


def seed_centers(points, count, rng):
    """Choose centers by sampling in proportion to squared nearest distance."""
    centers = [points[rng.integers(len(points))]]
    nearest = np.full(len(points), np.inf)
    for _ in range(count - 1):
        distance = np.sum((points - centers[-1]) ** 2, axis=1)
        nearest = np.minimum(nearest, distance)
        probabilities = nearest / nearest.sum()
        centers.append(points[rng.choice(len(points), p=probabilities)])
    return np.array(centers)


def kmeans(points, count, rng, restarts=25, max_steps=300):
    best = None
    for _ in range(restarts):
        centers = seed_centers(points, count, rng)
        previous = None
        for _ in range(max_steps):
            distance = cdist(points, centers, "sqeuclidean")
            labels = distance.argmin(axis=1)
            if np.array_equal(labels, previous):
                break
            previous = labels
            farthest = iter(np.argsort(distance.min(axis=1))[::-1])
            for group in range(count):
                members = labels == group
                centers[group] = points[members].mean(axis=0) if members.any() else points[next(farthest)]
        distance = cdist(points, centers, "sqeuclidean")
        labels = distance.argmin(axis=1)
        inertia = distance[np.arange(len(points)), labels].sum()
        if best is None or inertia < best[2]:
            best = labels, centers, float(inertia)
    return best


def ward_tree(points):
    """Compute Ward merges with a nearest-neighbor chain and cached distances."""
    n = len(points)
    distances = cdist(points, points, "sqeuclidean")
    np.fill_diagonal(distances, np.inf)
    sizes = np.ones(n, dtype=np.int64)
    nodes = np.arange(n)
    chain = []
    merges = []
    for step in range(n - 1):
        if not chain:
            chain.append(int(np.flatnonzero(sizes)[0]))
        while True:
            first = chain[-1]
            second = int(np.argmin(distances[first]))
            if len(chain) > 1:
                previous = chain[-2]
                if distances[first, previous] <= distances[first, second]:
                    second = previous
                    break
            chain.append(second)

        del chain[-2:]
        cost = distances[first, second]
        merges.append((cost, int(nodes[first]), int(nodes[second])))
        keep_size, drop_size = sizes[first], sizes[second]
        sizes[second] = 0
        remaining = np.flatnonzero(sizes)
        remaining = remaining[remaining != first]
        other_size = sizes[remaining]
        new_distance = (
            (other_size + keep_size) * distances[first, remaining]
            + (other_size + drop_size) * distances[second, remaining]
            - other_size * cost
        ) / (other_size + keep_size + drop_size)
        distances[first, remaining] = np.maximum(new_distance, 0)
        distances[remaining, first] = distances[first, remaining]
        distances[second, :] = np.inf
        distances[:, second] = np.inf
        nodes[first] = n + step
        sizes[first] += drop_size
    return merges


def cut_ward(merges, count):
    """Cut the tree by increasing merge cost, keeping ties topologically ordered."""
    n = len(merges) + 1
    parent = np.arange(n)
    representative = np.arange(2 * n - 1)
    for step, (_, first, _) in enumerate(merges):
        representative[n + step] = representative[first]

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for _, first, second in sorted(merges, key=lambda merge: merge[0])[: n - count]:
        parent[root(representative[second])] = root(representative[first])
    return np.unique([root(i) for i in range(n)], return_inverse=True)[1]


def batch_som(points, count, epochs=80):
    """Train a one-dimensional map with Gaussian neighbor updates."""
    centers = np.tile(points.mean(axis=0), (count, 1))
    centers[:, 0] = np.quantile(points[:, 0], np.linspace(0.1, 0.9, count))
    nodes = np.arange(count)
    grid_distance = (nodes[:, None] - nodes[None, :]) ** 2
    for radius in np.geomspace(1.4, 0.50, epochs):
        winners = cdist(points, centers, "sqeuclidean").argmin(axis=1)
        influence = np.exp(-grid_distance / (2 * radius**2))[winners]
        centers = (influence.T @ points) / influence.sum(axis=0)[:, None]
    return cdist(points, centers, "sqeuclidean").argmin(axis=1)


def dbscan(points, radius, min_points, tree=None):
    """Expand connected core neighborhoods and assign reachable border points."""
    tree = cKDTree(points) if tree is None else tree
    core = tree.query_ball_point(points, radius, return_length=True) >= min_points
    labels = np.full(len(points), -1)
    group = 0
    for index in np.flatnonzero(core):
        if labels[index] >= 0:
            continue
        labels[index] = group
        queue = deque([index])
        while queue:
            current = queue.popleft()
            neighbors = np.asarray(tree.query_ball_point(points[current], radius))
            unassigned = neighbors[labels[neighbors] < 0]
            labels[unassigned] = group
            queue.extend(unassigned[core[unassigned]])
        group += 1
    return labels


def gmm_em(points, count, rng, restarts=8, max_steps=400):
    """Estimate a full-covariance Gaussian mixture in log space."""
    n, dimension = points.shape
    regularizer = np.eye(dimension) * (1e-5 * points.var(axis=0).mean())
    common_covariance = np.cov(points, rowvar=False, bias=True)
    best = None
    for _ in range(restarts):
        means = seed_centers(points, count, rng)
        masses = np.full(count, n / count)
        covariances = np.repeat((common_covariance + regularizer)[None], count, axis=0)
        last_likelihood = -np.inf
        for step in range(max_steps):
            components = np.empty((n, count))
            for group in range(count):
                delta = points - means[group]
                covariance = covariances[group]
                log_determinant = np.linalg.slogdet(covariance)[1]
                mahalanobis = np.einsum("ni,ij,nj->n", delta, np.linalg.inv(covariance), delta)
                components[:, group] = np.log(masses[group] / n) - 0.5 * (
                    mahalanobis + log_determinant + dimension * np.log(2 * np.pi)
                )
            normalizers = logsumexp(components, axis=1)
            likelihood = normalizers.sum()
            if abs(likelihood - last_likelihood) <= 1e-7 * (1 + abs(likelihood)):
                break
            if step == max_steps - 1:
                break
            last_likelihood = likelihood
            responsibility = np.exp(components - normalizers[:, None])
            masses = responsibility.sum(axis=0)
            means = (responsibility.T @ points) / masses[:, None]
            for group in range(count):
                delta = points - means[group]
                weighted = delta * responsibility[:, group, None]
                covariances[group] = (weighted.T @ delta) / masses[group] + regularizer
        if best is None or likelihood > best[1]:
            best = components.argmax(axis=1), float(likelihood), step + 1
    return best


def order_labels(labels):
    """Use one-based cluster IDs ordered by decreasing membership; noise is -1."""
    clean = labels >= 0
    groups, counts = np.unique(labels[clean], return_counts=True)
    ranked = groups[np.argsort(-counts, kind="stable")]
    ordered = np.full_like(labels, -1)
    for index, group in enumerate(ranked, start=1):
        ordered[labels == group] = index
    return ordered
