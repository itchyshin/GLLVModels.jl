- **`gengamma_logpdf`: whole-number arguments and very large or very small values work (refs #1733).**
  Whole-number arguments are converted to floating point first, so the result no longer depends on
  the argument type. When `sigma * y` is too large or too small for the number type, the density uses
  `log(sigma) + log(y)`. Ordinary values are unchanged.
