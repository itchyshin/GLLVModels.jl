- **`linkfun`, `linkinv` and `mu_eta` accept link names; `Exponential` has a default link (refs #2221).** The six implemented links can be named by string or symbol, as in gllvmTMB.
  `default_link(Exponential())` is now `LogLink()`, matching gllvmTMB's `exponential()`; it previously had no method.
  The logit and complementary log-log inverse links and their derivatives stay finite at extreme linear predictors.
