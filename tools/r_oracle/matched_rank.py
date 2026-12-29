"""Write Gaussian data whose cell-count and unit-count BIC select different ranks."""
import csv
import math
import sys

n = 64
# The orthogonal cosine columns give ML covariance eigenvalues 2, 1.08, .5, .5.
# Adding rank two improves twice the likelihood by about 14, between the two
# penalties for three extra loadings: 3 log(64) and 3 log(256).
directions = ((1, 1, 1, 1), (1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1))
eigenvalues = (2.0, 1.08, 0.5, 0.5)
means = (1.0, 2.0, -1.0, 0.5)
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(("id", "a", "b", "c", "d"))
for unit in range(n):
    phase = math.tau * unit / n
    components = [math.sqrt(2 * eigenvalue) * math.cos(axis * phase)
                  for axis, eigenvalue in enumerate(eigenvalues, start=1)]
    values = [mean + sum(sign * component for sign, component in zip(direction, components)) / 2
              for mean, direction in zip(means, directions)]
    writer.writerow((unit + 1, *values))
