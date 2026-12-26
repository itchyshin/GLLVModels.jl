"""Write a small common fixture for the Gaussian R and Julia probes to stdout."""
import csv
import random
import sys

rng = random.Random(1226)
output = csv.writer(sys.stdout, lineterminator="\n")
output.writerow(["id", "a", "b", "c"])
for site in range(1, 61):
    latent = rng.gauss(0, 1)
    response = [
        mean + loading * latent + rng.gauss(0, 0.55)
        for mean, loading in zip((1.0, 2.0, -1.0), (0.9, 0.7, -0.65))
    ]
    output.writerow([site, *response])
