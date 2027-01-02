- **`loading_profile`: string level names and a positional `y` (#2192).** `level` may
  be `:unit`, `"unit"`, `:B` or `"B"`, and `loading_profile(fit, y)` works as well as
  `loading_profile(fit; y)`. A Boolean or infinite `grid_extent`, which was accepted
  before, is now refused. Profile values are unchanged.
