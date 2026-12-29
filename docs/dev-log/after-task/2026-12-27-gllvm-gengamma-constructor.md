# Generalized gamma constructor links

## 1. Goal

Give the ordinary Julia generalized gamma constructor the named link
argument used in R. Check which fitting calls the pinned packages admit.

## 2. Implemented

Julia accepts `gengamma(link = "log")`, `gengamma(link = "identity")`
and `gengamma(link = "inverse")`. The omitted link remains log. The
native positional string and link-object methods remain available.

## 3a. Decisions and Rejected Alternatives

The named Julia argument accepts the three canonical link strings or
their Julia link objects. The positional Julia string still accepts the
existing case and whitespace variation. Pinned R also constructs
`gengamma(link = "logit")`, while the Julia constructor refuses that link.
The pinned R and Julia formula fitters refuse the generalized gamma
marker on the checked wide models.

## 4. Files Touched

The constructor and its help are in `src/families/gengamma.jl`. The
response-family guide describes the verified links and fitting boundary.
The paired test scripts and the native generalized gamma test verify the
constructor, link functions and fit admission.

## 5. Checks Run

The pinned R build and the naming candidate returned identical
constructor tables. The ordinary Julia comparison passed 45 checks.
The focused native batch passed 389 checks, including the density grid,
the independent fit and the recovery test. The longest observed
independent-fit likelihood difference against its stored R reference was
6.23e-11.

The rebuilt local Julia site rendered 39 pages. The 25 navigation targets
passed. The rendered API shows the named link call, and the response-family
guide describes the checked fitting limits. The rendered imputation help
and both data layouts also passed the repeated check.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The paired fixture evaluates each link and inverse link at two inputs.
The logit probe demonstrates the difference in constructor admission.
The Julia regression tests the earlier positional spelling with
whitespace and the named call with the same noncanonical input.

## 7a. Issue Ledger

Two scoped cases add evidence for the shared constructor links and for
wide formula refusal. The ledger has 891 cases across 174 of 284 keys.
Both deletion controls passed.

## 8. Consistency Audit

The constructor and formula admission have separate evidence. The
independent density and fit checks use the existing Prentice reference
fixtures. Their numerical agreement does not establish the availability
of the generalized gamma family in R's ordinary formula fitter.

## 9. What Did Not Go Smoothly

The full native file includes experimental latent reference fits and
reached its runtime estimate before finishing. The focused run covers
the constructor, density, link and independent-fit tests. The broader
file remains unverified on this candidate.

## 10. Known Residuals

Shared canonical links have paired evidence. Broader R link-string
admission remains open, as do generalized gamma formula fits.

## 11. Team Learning

Check constructor admission and formula admission independently.
A family descriptor can exist even when the fitter refuses the model.

Memory receipt: D-392 and the ordinary Julia workflow decision.
Golden Set: four constructor calls and three paired link options.

## 12. Cross-Product Coverage

The shared link formulas and the checked refusal are covered.

`does NOT cover`

Latent generalized gamma or additional R link strings.
