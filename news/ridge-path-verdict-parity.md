- **`ridge_path`: per-trait stability verdict, as in gllvmTMB.** `GLLVModels.ridge_path_verdict`
  labels each trait `interior`, `penalty-determined` or `insufficient`, and the multi-line
  display of a path prints these labels under the table.
  - `ridge_path` now stops with an `ArgumentError` on: `loading_ridge` passed next to `tau`
    (it replaced the ridge at every grid point, so the `tau` labels were wrong), a
    value that is zero or infinite only after conversion to `Float64` in `tau`, data with no
    traits, and `trait_names` given as a single string. Repeated trait names are accepted;
    the per-trait classification is then not given.
