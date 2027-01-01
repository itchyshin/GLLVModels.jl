- **NB1 score and curvature keep accuracy for counts above 10000 near the Poisson limit (refs #1838).** The digamma
  and trigamma differences now use term-by-term Stirling series when `r = μ/φ` is at least 20.
