- **NB2, NB1, GP-1, Gamma and Tweedie fitters refuse a link they do not support (refs #1161, #1390).**
  Logit, probit and complementary log-log links now give an `ArgumentError`; before, some of these
  fits returned `converged = true` for a meaningless model. `IdentityLink()` and `InverseLink()`
  stay available on the ungrouped fitters. The fitters with a dispersion per group or per trait take
  `LogLink()` only, also with `hessian = :fisher`, because the other two links failed on many data
  sets. This includes `fit_gllvm` with `disp_group`, and `fit_gllvm` for NB1, whose default is one
  dispersion per trait; for a shared dispersion with another link call `fit_nb1_gllvm`.
