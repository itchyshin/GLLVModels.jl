# After task: several starts for Student-t fits (refs #1153, #2173)

## What changed

`fit_studentt_gllvm` takes `n_init` (default 1, so existing results do not change), using the
shared `_best_of_starts` helper. Two differences from the count families: the drawn loadings are
scaled by the response spread (identity link), and a fit flagged only for `nu` at the Gaussian
limit ranks with converged fits, so a higher boundary maximum is not passed over.

Student-t does not use the `reports_stall` rule that #2247 added for the count families. It was
tried here and let an unconverged point with one scale collapsing (-71.12, sigma 0.004 of the
spread) beat a converged start (-75.60); the case is now a test. So an unconverged start with a
higher log-likelihood does not displace a converged one.

## Evidence

Seed-2 draw of #1153 with the default shared scale, one thread, kohaku:

| n_init | Julia 1.13.1 | Julia 1.10.12 |
|---|---|---|
| 1 | -234.357 to -234.923 | -235.241 |
| 6 | -228.846 to -229.207 | -229.510 |

The ranges on 1.13.1 are two separate runs of the same branch.

Simulated 8 x 30, `K = 2`, one scale per trait (`MersenneTwister(1003)`, Julia 1.13.1):
-371.28 to -371.31 at `n_init = 1`, -368.82 to -368.69 at `n_init = 2` (two runs).

Deterministic alternative starts (nu = 10, winsorised, normal-score, MAD scale) were tried on the
shared-scale seed-2 draw; none reached the best maximum, so no extra default start was added.

## Limits

The default start can still end low, and `converged = true` still means a stationary point only.
More starts do not guarantee the global maximum, and which maximum a start reaches varies with
Julia version and `--check-bounds`. Seed 3 and the R grid were not run. The full suite was not run.
