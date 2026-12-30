- **Plot data and optional Makie figures for ordination (refs #168).** New
  `latent_scores_plot_data`, `loadings_plot_data` and `biplot_plot_data` return
  plot-ready rows without a plotting dependency. Loading a Makie backend (for
  example `using CairoMakie`) enables `latent_scores_figure`, `loadings_figure`
  and `biplot_figure` through the new `GLLVMMakieExt` extension.
