- **Docs: `confint` works in Julia on per-trait ordinal and grouped Tweedie fits
  (refs #1187).** The README, the parity table, the confidence-interval page and the
  roadmap called these intervals unavailable or a follow-up. For grouped Tweedie, Wald and
  profile intervals hold the power at its fitted value; the bootstrap estimates it again
  if the fit did. The R bridge still refuses intervals for per-trait ordinal fits. No
  code changes.
