# Covariance plots reuse the #2190 data preparation

Shinichi approved local continuation from the #2190 owner revision
`41fa44e307bc54698cab8fc4b378482622de5b20`. The three public plot
functions return a figure with SVG display and preserve access to
`data` and `meta`. Use `format = :data` for the named tuple.

The forest segments, confidence-eye coordinates, and ellipse geometry
follow `R/plot-covariance-tables.R` from gllvmTMB
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. The eye width uses the
difference between the transformed bounds. Its center is the transformed
estimate. The standard-normal and one-degree-of-freedom chi-square
cutoffs cancel when computing that width.

The Julia SVG shares the package's existing diverging colour scale.
Its layout can differ from ggplot. The coordinate comparison in
`tools/r_oracle/covariance_plot_draw.py` decodes the drawn SVG marks
back into the original panel coordinates. Intervals, labels,
missing-interval points and stars are compared as separate layers.

The local continuation applies to #2190. The separate D-394 hold on
#2110 remains in effect.
