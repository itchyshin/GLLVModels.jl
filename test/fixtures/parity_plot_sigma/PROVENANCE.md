# Provenance: parity_plot_sigma

Reference: R package gllvmTMB at commit c6a2bce (the pin used by the parity scorecard),
`R/plot-covariance-tables.R` (`plot_Sigma_table`, `plot_Sigma_heatmap`, `plot_correlations`)
and `R/plot-gllvmTMB.R` (`.gtmb_plot_contract`, which stores the plot data in
`attr(p, "gllvmTMB_data")`).

`gen_parity_plot_sigma.R` builds `sigma_rows`-style data frames (the example in R's own
documentation, plus a two-level table with a diagonal and partial intervals) and fits a
Gaussian `latent(0 + trait | site, d = 2, unique = FALSE)` model on `gauss_k2.csv`
(the scorecard dataset `gauss_k2`: p = 6, n = 200, seed 102). It writes
`attr(plot_*(...), "gllvmTMB_data")` to the `*.csv` files in this directory
(`na = "NA"`, factors as text), and the `.trait_x` factor levels of two heatmaps to
`trait_levels.tsv`. `generated_with.txt` records the installed gllvmTMB and R versions.

Regenerate (on Totoro, `source ~/gllvm-build-1206/env.sh` first):

    cd test/fixtures/parity_plot_sigma && Rscript gen_parity_plot_sigma.R .

The Julia test `test/auto/test_plot_sigma_data.jl` reads these CSV files; R is not needed
to run it. The fitted cases are compared at the scorecard tolerance (1e-4 relative, 1e-4
absolute floor below 0.05); the table-input cases are compared exactly.
