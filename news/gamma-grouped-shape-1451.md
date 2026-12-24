- **`fit_gamma_gllvm_grouped_cov`: leave the two-shape interpolation ridge (refs #1451).**
  When the first run leaves any shape above `1e5`, the fitter resets those shapes to 5
  and reoptimises once. The restart is kept only when it converges and strictly fewer
  groups remain above `1e5`. A genuine large shape climbs back above `1e5`, so that run
  is left unchanged.
