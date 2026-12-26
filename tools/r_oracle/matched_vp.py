"""Write four traits whose sample covariance has known rank-one and diagonal parts."""
import csv
import math
import sys

n = 64
output = csv.writer(sys.stdout, lineterminator="\n")
output.writerow(["id", "a", "b", "c", "d"])
for site in range(n):
    phase = math.tau * site / n
    latent = math.sqrt(2.0) * math.cos(phase)
    response = [
        mean + loading * latent + math.sqrt(2.0) * sd * math.cos(k * phase)
        for k, (mean, loading, sd) in enumerate(
            zip((1., 2., -1., .5), (.9, .7, -.65, .5), (.55, .6, .45, .7)),
            start=2,
        )
    ]
    output.writerow([site + 1, *response])
