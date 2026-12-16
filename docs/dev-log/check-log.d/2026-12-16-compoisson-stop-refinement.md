# COM-Poisson stopped Optim refinement

- Julia 1.13.4 and Optim 1.13.3, one Julia and BLAS thread, private package branch.
- Focused checks passed 84 assertions. The 28 new tests cover both tolerance boundaries, optimizer flags and ineligible stops.
- Three exact failed-fold training replays preserved the original Optim stop and packed norm, entered the bounded fallback and passed unchanged natural endpoint checks. Each used 858 measured counts. The run took 201.42 seconds and computed no held scores.
- The evidence is recorded in the [after-task report](../after-task/2026-12-16-compoisson-stop-refinement.md).
- The source-separate Boolean stop-schema tightening passed 90 focused and 26 frozen-tuple checks. No optimizer replay was repeated.
