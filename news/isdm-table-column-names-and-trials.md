- **`isdm_table`: `trait` and `unit` may be strings, and `n_trials` may name a column.** This
  matches gllvmTMB. `n_trials` values that are not integers, and `weights` that are not finite
  non-negative numbers, stop with an `ArgumentError`. `fit_isdm_gllvm` called with a formula
  still takes `trait` and `unit` as symbols.
