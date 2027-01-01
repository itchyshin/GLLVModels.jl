- **`spde_projector`: a `tris` entry outside `1:N` is refused (refs #1807).** It indexed `nodes` with the
  entries of `tris` under `@inbounds`, with no check that they are node indices. It now throws an
  `ArgumentError` naming the first bad entry, and also checks that `nodes` is `N × 2`. `spde_fem`
  already refused such an entry. Valid meshes are unchanged.
