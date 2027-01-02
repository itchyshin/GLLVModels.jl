- **`coef_table` / `coeftable`: standard errors of dispersions and standard deviations are now on the natural scale (refs #2336).**
  These rows had a natural-scale estimate with a log-scale standard error, so `z` and `p`
  were wrong. `std_error` is now `estimate * se(log estimate)` (delta method), and `tidy`
  rows built from `coef_table` change the same way. `z` and `pvalue` are now `NaN` for these
  positive parameters, since a test against zero has no meaning for them. `confint`,
  `stderror`, `vcov` and the interval bounds are unchanged; Wald results of `confint` gain a
  `log_scale` field.
