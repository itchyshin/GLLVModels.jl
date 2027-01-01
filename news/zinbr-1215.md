- **`fit_zinb_gllvm`, `fit_zinb_gllvm_cov`, `fit_hurdle_nb_gllvm`: an NB2 size the data cannot estimate is reported as not converged, and its standard error is `NaN` (refs #2046).**
  On zero-inflated Poisson counts these fits stopped at a size `r` of 200 to 800 with
  `converged = true`, although the Wald standard error of `log r` was 5 to 18 (a 95% interval over
  many orders of magnitude). After the fit the standard error of `log r` is now computed; when it
  is above 5, or `r` is above 1e6, the fit returns `converged = false` and one warning. All
  estimates and the log-likelihood are kept. `confint` gives `NaN` for `r` only and keeps the
  standard errors of the other terms. A bootstrap refit with such an `r` still counts for every
  other term. Most fits to counts without overdispersion are flagged: use the zero-inflated or
  hurdle Poisson fit for them. The check adds one finite-difference Hessian to a converged fit
  (0.3 to 1.5 s on fits of 4 to 25 s).
