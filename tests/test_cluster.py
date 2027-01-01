import math
import random

import pytest

from optics import cluster, core_distances, euclidean, optics


def blobs(seed=0):
    rng = random.Random(seed)
    points = []
    for centre in ((0.0, 0.0), (10.0, 10.0)):
        for _ in range(30):
            points.append([centre[0] + rng.gauss(0, 0.4), centre[1] + rng.gauss(0, 0.4)])
    return points


def test_two_separated_blobs_get_two_clusters():
    points = blobs()
    result = cluster(points, eps=2.0, min_samples=4, threshold=1.5)
    labels = result["labels"]
    first = {label for label in labels[:30] if label != -1}
    second = {label for label in labels[30:] if label != -1}
    assert len(first) == 1 and len(second) == 1
    assert first != second
    assert -1 not in labels[:30]        # the dense blob is entirely inside one cluster


def test_core_distances_shrink_in_a_dense_region():
    points = [[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [10.0, 10.0]]
    cores = core_distances(points, eps=5.0, min_samples=3)
    assert cores[0] is not None and cores[0] < 0.3
    assert cores[3] is None


def test_ordering_covers_every_point_once():
    points = blobs(seed=1)
    ordering, reachability, cores = optics(points, eps=2.0, min_samples=4)
    assert sorted(ordering) == list(range(len(points)))
    assert len(reachability) == len(points)


def test_all_noise_when_min_samples_is_too_large():
    points = blobs(seed=2)
    result = cluster(points, eps=0.5, min_samples=40, threshold=0.4)
    assert set(result["labels"]) == {-1}


def test_euclidean_distance():
    assert euclidean([0.0, 0.0], [3.0, 4.0]) == pytest.approx(5.0)


def test_validation():
    with pytest.raises(ValueError):
        optics([], 1.0, 3)
    with pytest.raises(ValueError):
        optics([[0.0]], 0.0, 3)
    with pytest.raises(ValueError):
        optics([[0.0]], 1.0, 1)
    with pytest.raises(ValueError):
        core_distances([[0.0]], 1.0, 1)
