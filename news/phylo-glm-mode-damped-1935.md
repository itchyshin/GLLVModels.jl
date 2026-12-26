- **`phylo_glm_marginal_loglik`: no more values such as -1e14 (refs #1935).** When the intercepts
  were far below the data, the first step of the search for the phylogenetic effects went much
  too far, and the function returned the value at a point far from the mode, with no message
  (-1.6e14 for a three-species example with counts of 200 and intercepts of 0). The step is now
  halved until it no longer goes downhill. `fit_phylo_glm` uses the same function. Where the old
  search reached the mode, the value is the same up to rounding.
