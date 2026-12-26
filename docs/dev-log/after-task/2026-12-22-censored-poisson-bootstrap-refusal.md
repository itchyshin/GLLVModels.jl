# After task: censored Poisson intervals, bootstrap refusal and R comparison

Date: 2026-12-22. Refs #1651.

## What changed

- `confint(fit, Y; method = :bootstrap)` for a `CensoredPoissonFit` throws an `ArgumentError`. The censoring limits of the uncensored cells are not known, so censored data cannot be simulated from the fit. Before this change the call returned NaN limits with no converged replicate.
- Wald and profile intervals are unchanged.
- `docs/src/response-families.md` no longer lists the bootstrap, no longer says that gllvmTMB has no working `censored_poisson()`, and says when `mask` and `offset` must be given again.

## What this replaces

The note of 2026-12-03 says that the bootstrap goes through the shared layer and that there is no gllvmTMB comparison. Both statements were superseded today. That note is kept as written.

## Evidence

- An independent derivation of the log-likelihood and its first two derivatives agrees with the code to 1e-9 or better.
- R and Julia were compared on four data sets: 154 quantities, none outside the scorecard tolerance `1e-6 + 1e-4 * max(|R|, |Julia|)`.
- The new and neighbouring test files gave 1732 passes and no failures. Each of four planted faults made the tests fail.
- Fits that worked before are unchanged bit for bit. No public name is added.
- Versions: Julia 1.13.1, R 4.6.1, gllvmTMB 0.9.0 (`c6a2bced7`), TMB 1.9.25.

## Limits

- Interval coverage was not studied.
- `confint` checks only the size of `Y` for this fit type, not its values. The intervals describe the data the fit was made on.
- The scorecard data record counts above 4 with limit 4, while both packages read limit C as "Y at least C". The two packages agree on these data, but the data do not show recovery of the simulated values.
