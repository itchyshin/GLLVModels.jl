# Draw the fitted isotropic spatial range

The Julia renderer continues #2110 at
`cf30526907e279d905a2f17b2fd5d8a2fb15cf8d`. The practical range and
361-vertex construction follow gllvmTMB `R/plot.R` at
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. Both draw on equal axes
and retain the zero guides. The second mode uses dashed guides.

`plot_anisotropy` draws by default. Its explicit `return_data=true`
returns the geometry. `plot_anisotropy2` exposes the geometry and
fitted range metadata on its figure. An ordinary spatial fit retains the
mesh coordinate names. Matrix fits can supply the names through `axes`.

The drawing is an isotropic practical-range report for order-two
two-dimensional SPDE fits. The SVG comparison checks the actual
normalized marks separately from the fitted Julia and R ranges.
The checks satisfy the local drawing requirement for these two
methods under D-394. Remote approval and merge state are separate.
