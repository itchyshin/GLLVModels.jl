- **`spde_mesh_grid`: unusable input is now an `ArgumentError`.** This covers non-finite or non-numeric
  coordinates, limits or `pad`, an empty point set, limits with equal endpoints or not two values, and a
  grid too narrow for distinct nodes (for example a constant axis with `pad = 0`). A negative `pad` and
  decreasing limits are still accepted.
