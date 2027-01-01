"""Two blobs at different densities: one eps cannot separate both, and the reachability plot shows it."""
import random

from optics import cluster, optics

rng = random.Random(0)
dense = [[rng.gauss(0, 0.3), rng.gauss(0, 0.3)] for _ in range(60)]
sparse = [[10 + rng.gauss(0, 1.2), 10 + rng.gauss(0, 1.2)] for _ in range(40)]
points = dense + sparse

result = cluster(points, eps=2.0, min_samples=4, threshold=0.9)
labels = result["labels"]
groups = {}
for index, label in enumerate(labels):
    groups.setdefault(label, []).append(index)
print(f"  {'label':>6} {'points':>7} {'from the dense blob':>20}")
for label in sorted(groups):
    members = groups[label]
    dense_members = sum(1 for index in members if index < 60)
    print(f"  {label:>6} {len(members):>7} {dense_members:>20}")

print()
print("the reachability values along the traversal, every 10th point")
ordering, reachability, cores = optics(points, eps=2.0, min_samples=4)
for position in range(0, len(ordering), 10):
    index = ordering[position]
    value = reachability[index]
    shown = "inf" if value == float("inf") else f"{value:.2f}"
    print(f"  position {position:>3}  point {index:>3}  reachability {shown:>6}  core {'-' if cores[index] is None else f'{cores[index]:.2f}'}")
print()
print(f"threshold used: {result['threshold']:.2f}; a spike above it is the gap between clusters")
