# Seeded binomial simulation for the pinned R Julia engine

The Julia-engine R method draws successes one response at a time using
`rbinom()`. The ordinary Julia opt-in uses the same cell and replicate
stream order, with ranks computed on integer successes. Native Julia
simulation uses its existing sampler.

The seeded rule implements the inversion and BTPE mathematics described
by [Kachitvichyanukul and Schmeiser (1988)](https://doi.org/10.1145/42372.42381)
and checks stream behavior against the [R 4.5.3 implementation](https://raw.githubusercontent.com/wch/r-source/tags/R-4-5-3/src/nmath/rbinom.c).
Its trial and probability grid straddles the effective mean of 30.
The Julia implementation uses a log mass ratio, with the pinned
runtime's version-specific correction to that ratio and its signed
32-bit arithmetic in the normal squeeze. At the R integer limit
the rule uses the binomial upper-tail quantile. Test the pinned version
again before changing the stream contract.
