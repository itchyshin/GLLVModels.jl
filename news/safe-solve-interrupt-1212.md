- **Laplace inner solve: `_safe_solve` rethrows `InterruptException`.** The bare
  `catch` that turns a singular inner Newton system into a graceful stop also
  swallowed a Ctrl-C that landed in that solve. The solve now passes it on. The
  objectives of most family fits (Poisson, NB2, NB1, binomial, Gamma, Beta and
  others) have their own `catch`, which can still swallow it, so such a fit may
  keep running after a Ctrl-C. Other solve errors still return `nothing` as
  before.
