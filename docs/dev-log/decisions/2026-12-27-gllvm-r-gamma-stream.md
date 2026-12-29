# Gamma–Poisson draw order for the R Julia engine

The explicit Julia simulation rule uses a Gamma draw followed
immediately by a Poisson draw for each count. The order matters
even when fitted means and dispersion are held fixed. NB2 has one
size per fitted dispersion group. NB1 has a Gamma shape of
conditional mean divided by the fitted linear overdispersion.

The Gamma sampler follows the GS and GD mathematics of Ahrens and
Dieter ([1974](https://doi.org/10.1007/BF02293108),
[1982](https://doi.org/10.1145/358315.358390)).
The precision thresholds and consumed uniforms are verified against
[R 4.5.3 Gamma](https://raw.githubusercontent.com/wch/r-source/tags/R-4-5-3/src/nmath/rgamma.c)
and the R negative-binomial RNG. The explicit seed uses the existing
per-call R uniform, normal and exponential stream. The Julia-native
positional residuals keep the existing draw convention.
