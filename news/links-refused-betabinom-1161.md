- **Beta-binomial fitters refuse a link they do not support (refs #1161).**
  They take `LogitLink()`, `ProbitLink()` or `CLogLogLink()`; any other link now gives an
  `ArgumentError`. Before, a log link returned a log-likelihood of `-Inf`, and some other
  unsupported links were fitted and returned a number.
