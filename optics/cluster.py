"""OPTICS: density-based clustering that does not assume one density.

DBSCAN needs a single eps, so a dense cluster and a sparse one cannot both be found with the same number.
OPTICS keeps eps as an upper bound only: for each point it records the smallest radius at which that point
becomes a core point, and the reachability distance from the point before it in the traversal. A flat, low
stretch of the reachability plot is a cluster; a spike is the gap between clusters. Cutting the plot at a
threshold is the extraction step, and the plot itself is the honest output.
"""
from __future__ import annotations

import heapq
import math

UNREACHABLE = float("inf")


def euclidean(first, second) -> float:
    return math.dist(first, second)


def _neighbours(points, index, eps):
    return [other for other in range(len(points)) if other != index and euclidean(points[index], points[other]) <= eps]


def core_distances(points, eps: float, min_samples: int):
    """The distance to the min_samples-th nearest neighbour, or None when the point is not a core point."""
    if min_samples < 2:
        raise ValueError("min_samples must be at least 2")
    result = []
    for index in range(len(points)):
        distances = sorted(euclidean(points[index], points[other]) for other in range(len(points)) if other != index)
        if len(distances) < min_samples - 1 or distances[min_samples - 2] > eps:
            result.append(None)
        else:
            result.append(distances[min_samples - 2])
    return result


def optics(points, eps: float = 1.0, min_samples: int = 5):
    """Return (ordering, reachability, core distance per point) for the reachability plot."""
    if eps <= 0:
        raise ValueError("eps must be positive")
    if min_samples < 2:
        raise ValueError("min_samples must be at least 2")
    rows = [list(map(float, point)) for point in points]
    if not rows:
        raise ValueError("no points")
    count = len(rows)
    cores = core_distances(rows, eps, min_samples)
    processed = [False] * count
    reachability = [UNREACHABLE] * count
    ordering = []
    for start in range(count):
        if processed[start]:
            continue
        processed[start] = True
        ordering.append(start)
        if cores[start] is None:
            continue
        seeds = []
        for neighbour in _neighbours(rows, start, eps):
            if processed[neighbour]:
                continue
            candidate = max(cores[start], euclidean(rows[start], rows[neighbour]))
            if candidate < reachability[neighbour]:
                reachability[neighbour] = candidate
                heapq.heappush(seeds, (candidate, neighbour))
        while seeds:
            distance, current = heapq.heappop(seeds)
            if processed[current]:
                continue
            processed[current] = True
            ordering.append(current)
            if cores[current] is None:
                continue
            for neighbour in _neighbours(rows, current, eps):
                if processed[neighbour]:
                    continue
                candidate = max(cores[current], euclidean(rows[current], rows[neighbour]))
                if candidate < reachability[neighbour]:
                    reachability[neighbour] = candidate
                    heapq.heappush(seeds, (candidate, neighbour))
    return ordering, reachability, cores


def extract_clusters(ordering, reachability, cores, threshold):
    """Cut the reachability plot: a run of low reachability is a cluster, a spike is noise.

    The first point of the traversal has no predecessor, so its reachability is infinite by definition and
    it is treated as the start of a cluster rather than as noise.
    """
    labels = [-1] * len(reachability)
    cluster_id = -1
    started = False
    for position, index in enumerate(ordering):
        reach = reachability[index]
        if position == 0 and cores[index] is None:
            labels[index] = -1
            continue
        if position > 0 and (reach > threshold or reach == UNREACHABLE):
            labels[index] = -1
            started = False
            continue
        if not started:
            cluster_id += 1
            started = True
        labels[index] = cluster_id
    return labels


def cluster(points, eps: float = 1.0, min_samples: int = 5, threshold=None):
    ordering, reachability, cores = optics(points, eps, min_samples)
    if threshold is None:
        finite = [value for value in reachability if value != UNREACHABLE]
        threshold = (sorted(finite)[len(finite) // 2] if finite else eps)
    labels = extract_clusters(ordering, reachability, cores, threshold)
    return {"labels": labels, "ordering": ordering, "reachability": reachability, "core_distance": cores, "threshold": threshold}
