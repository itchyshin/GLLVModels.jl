# Provenance: parity_mi_discrete

Reference: R package gllvmTMB, commit c6a2bced70daa1b8cdf2e1fa7679a5ec3fe4d4d9 (c6a2bce), installed
build with `build-provenance.dcf` GitSHA identical, R 4.x, version 0.9.0.

`generate.R` rebuilds the two fixture designs from gllvmTMB `tests/testthat/test-missing-predictor-categorical.R`
(`.make_miu_uni`, seed 808) and `test-missing-predictor-ordered.R` (`.make_mio_uni`, seed 707): two traits,
Gaussian, 60 sites, the discrete predictor set to NA at sites 5, 14, 27, 41, 53, no latent axes. It fits

    value ~ 0 + trait + (0 + trait):z + mi(x)    with  impute_model(x ~ z + w, family = categorical())
                                                  or    impute_model(x ~ z + w, family = cumulative_logit())

and writes `<case>_data.csv` (wide data, one row per site, empty x = missing) and `<case>_fit.csv`
(logLik and every coefficient). Run: `Rscript generate.R <outdir>` (needs gllvmTMB at c6a2bce).

Parametrisation notes for the comparison:
- Response contrasts for x: R uses treatment contrasts for the unordered factor and `contr.poly` for the
  ordered factor. The CSV stores level effects converted to treatment form (level 2 and 3 minus level 1) and
  the trait intercepts shifted to the first level, so Julia (treatment contrasts) compares directly.
  The likelihood is identical under either coding.
- `beta_x.k.j` (categorical): block for level k (k = 2, 3), predictor design column j (intercept, z, w).
- `beta_x.j`, `cutpoint.k` (cumulative logit): design (z, w), no intercept; cutpoints reconstructed from R's
  free raw vector (c1, log increments).
- `sigma` is the shared residual sd (ML).
