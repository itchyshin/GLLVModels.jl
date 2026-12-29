# Seeded Beta draws for the R Julia engine

On the grouped Beta-logit model, the conditional Beta shapes are
`mu * phi` and `(1 - mu) * phi`, using the fitted precision for each response.
The R simulation rule clips the conditional mean a small distance inside
the unit interval before forming these shapes. The prediction and Pearson
residual paths still use the unmodified fitted mean.

The seeded sampler uses Cheng's published BB and BC envelope-rejection
methods. A shape at or below one selects BC. The comparison independently
checks draws and the following uniforms against the R 4.5.3 implementation,
including both orders of the shapes and values immediately above one.
The compatible draw order is local to each simulation call.

- R. C. H. Cheng, *Generating beta variates with nonintegral shape parameters*. [Communications of the ACM, 1978](https://doi.org/10.1145/359460.359482)
- The R oracle and its numeric thresholds. [R 4.5.3 Beta sampler](https://raw.githubusercontent.com/wch/r-source/tags/R-4-5-3/src/nmath/rbeta.c)
