# Wald refusal on non-converged fits: bridge profile route repaired

refs #1608, refs #780. PR 1608 merged with main `2567fb2e5`.

The Gaussian bridge profile route (`_bridge_compute_ci_gaussian`) called the Wald
`confint` for its names and estimates, so it raised the new Wald refusal on a fit that
did not converge. It now reads both from the packed layout.

Totoro, Julia 1.13.1, 4 threads, 1 BLAS thread:

- `test/auto/test_bridge_profile_unconverged_1608.jl`: 18 passed. On the merge without
  the repair: 4 passed, 1 error. On main: 16 passed, 2 failed (main has no refusal).
- Bridge profile payloads compared with main by a hash of names, estimates, bounds and
  note: equal for 8 converged fits and for 5 fits that did not converge, one of them a
  complete `bridge_fit` call.
- `test/auto/test_news_fragments.jl`: 159 passed.
- Full suite in 8 shards at `e81f1a2c3`: 69353 passed, 1 failed. The failure is
  `test_phylo_latent_twin.jl:90` (`fh.converged`). The same file gives the same result,
  91 passed and 1 failed, on main `2567fb2e5`.
- Julia 1.10.12, eight interval and bridge test files, the new one included: 937 passed.
