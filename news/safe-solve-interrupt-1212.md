- **Laplace inner solve: `_safe_solve` rethrows `InterruptException`.** The bare
  `catch` that turns a singular inner Newton system into a graceful stop also
  swallowed a Ctrl-C that landed in that solve. The solve now passes it on. Other solve
  errors still return `nothing` as before.
