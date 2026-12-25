- **Docs: Tweedie Wald and profile intervals hold the estimated power fixed (refs #1020).** There
  is no interval for the power. A fit with `power_group = :species` agrees with gllvmTMB's fit with
  `latent(..., unique = FALSE)`, but its Wald intervals are narrower, because gllvmTMB's standard
  errors include the power; the dispersion `phi` is affected most. Fits with one shared power are a
  different model and should not be compared with it. The confidence-interval page, the parity page
  and the `confint` docstring now say that the power is held. `method = :bootstrap` estimates the
  power again in every replicate, unless it was fixed in the fit. No result changes.
