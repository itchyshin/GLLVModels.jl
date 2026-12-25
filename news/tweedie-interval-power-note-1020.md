- **Docs: Tweedie Wald and profile intervals hold the estimated power fixed (refs #1020).** They
  are narrower than gllvmTMB's, whose standard errors include the power; the dispersion `phi` is
  affected most, and there is no interval for the power. The confidence-interval page, the parity
  page and the `confint` docstring now say so and point to `method = :bootstrap`, which estimates
  the power again in every replicate. No result changes.
