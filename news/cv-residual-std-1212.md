- **`CVResult.residual_std`: 1 is no longer given as its target (refs #1212).** Cross-validation scores
  held-out cells at estimated values, so this number is usually above 1 even when the fitted model is
  correct, for `split = :random`, `:site` and `:species` (for 0/1 data the last two are often close to 1).
  The docstring now gives the reason for each split
  and, for Gaussian site and species splits, the value to expect. The printed summary no longer says
  "target ≈ 1". Only text changed; the returned values are the same.
