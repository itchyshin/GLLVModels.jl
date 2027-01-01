- **Ctrl-C is no longer swallowed by bare `catch` blocks in the phylogenetic, grouped and missing-predictor fitters (refs #1049).** An interrupt raised inside
  one of them was turned into the block's fallback (a `1e12` objective value, `NaN` or `nothing`) and the run
  carried on. These blocks now rethrow `InterruptException` first. Every other error is handled as before, so no
  estimate, log-likelihood or verdict changes.
