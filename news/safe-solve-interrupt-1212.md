- **Laplace inner solve: `_safe_solve` rethrows `InterruptException`.** The bare
  `catch` that turns a singular inner Newton system into a graceful stop also
  swallowed Ctrl-C, so an interrupted fit kept running. Other solve errors still
  return `nothing` as before.
