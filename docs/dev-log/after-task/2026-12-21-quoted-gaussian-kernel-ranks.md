# Quoted Gaussian kernel rank selection

The quoted Julia formula uses the source selector for two named fixed
kernels on the same grouping. The caller supplies the matrices, their
common label order, and a positive fixed observation SD. Numeric ranks
stay fixed. Automatic ranks can use blocked CV with the existing bounded
restart policy. A fixed positive companion stays out of the selected-rank
record while still contributing to the fitted covariance.

## Checks

The shared measured fixture reverses matrix label order relative to data
order. With two rank candidates, the quoted and explicit source calls
agree on all fold scores, restart records, and selected parameters.
The selected ranks are (1, 1). The numeric formula and fixed source
fit agree. An unequal-rank check fixes the first source at one and
searches the second at two. Its fold scores and fitted parameters
match the equivalent source and all-automatic calls. The selected
rank record contains only the second source's name.

Julia 1.10.14 and 1.13.5 passed 110 assertions each for the quoted-formula
implementation and its neighboring formula tests. The fixed-companion
follow-up passed 30 focused assertions on each version. The checks
used one thread and forced bounds checking. Controls cover duplicate
names, missing kernel labels, fixed residual SD, negative candidates,
and a zero-rank companion under restarts.

## Limits

This formula route covers the Gaussian identity-link design. The restart
option still requires one measurement per group and the default optimizer
budget. The local branch retains the reviewed opt-in policy. No release
or deployment was made.
