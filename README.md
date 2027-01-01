# optics-clustering

OPTICS: density-based clustering that does not assume one density. DBSCAN needs a single eps, so a dense
cluster and a sparse one cannot both be found with the same number. OPTICS keeps eps only as an upper bound
and records, for each point, the smallest radius at which it becomes a core point and the reachability
distance from the previous point in the traversal. A flat, low stretch of that reachability plot is a
cluster; a spike is the gap between clusters.

## Layout

```
optics/cluster.py     euclidean, core_distances, optics (priority-queue traversal), extract_clusters, cluster
tests/test_cluster.py two separated blobs, core distances, full ordering, all-noise, errors
demo.py               a dense blob and a sparse one, with the reachability values printed
```

## Run it

```
python3 -m pytest -q
python3 demo.py
```

## Real output

```
   label  points  from the dense blob
      -1       8                    0
       0      60                   60
       1      32                    0

the reachability values along the traversal, every 10th point
  position   0  point   0  reachability    inf  core 0.15
  position  10  point  54  reachability   0.12  core 0.11
  position  20  point  34  reachability   0.06  core 0.08
  position  30  point   9  reachability   0.14  core 0.21
  position  40  point  50  reachability   0.15  core 0.24
  position  50  point  10  reachability   0.12  core 0.17
  position  60  point  60  reachability    inf  core 0.70
  position  70  point  93  reachability   0.45  core 0.39
  position  80  point  70  reachability   0.44  core 0.45
  position  90  point  76  reachability   0.63  core 0.94

threshold used: 0.90; a spike above it is the gap between clusters
```

Tests:

```
......                                                                   [100%]
6 passed in 0.01s
```

## What the numbers say

- The dense blob of 60 points is found whole as one cluster with no noise, and the sparse blob of 40 splits
  into one cluster of 32 and 8 points left as noise at the threshold used. That is the behaviour OPTICS is
  for: one eps (2.0) covers both densities, and the extraction threshold decides how much of the sparse
  region counts.
- The reachability values along the traversal show the structure directly: inside the dense blob they sit
  between 0.06 and 0.15, then the first point of the sparse blob has infinite reachability (a new start),
  and the sparse values are 0.44 to 0.63. A spike is visible at the boundary without any clustering at all.
- Core distances track local density: 0.15 in the dense blob against 0.70 at the start of the sparse one.
- 100 points are clustered in well under a second; the traversal is O(n^2) distance computations.

## Limits

- O(n^2) time and memory in the distance computations. A spatial index would be needed for anything large.
- The extraction is a single threshold cut of the reachability plot, not the xi method, so it cannot find
  clusters nested inside clusters automatically.
- Pure Python with `math.dist`, so distance computation dominates the runtime.
- Points must be numeric vectors of the same dimension; there is no precomputed distance matrix input and no
  custom metric.
- Two of my extraction attempts were wrong before this one: the first marked the first point of the
  traversal as noise because its reachability is infinite by definition, and the second started a cluster
  even when there were no core points at all. Both are pinned by tests now.
