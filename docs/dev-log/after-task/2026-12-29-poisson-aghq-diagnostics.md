# Conditional diagnostics for Poisson quadrature fits

## 1. Goal

Check ordinary conditional Poisson residuals and Q–Q plots on
complete and masked rank-one quadrature fits.

## 2. Implemented

The paired oracle fits each model with 15 quadrature nodes and
checks the public residuals and plot calls. The documentation
describes how the conditional rates and missing outcomes enter
the diagnostics.

## 3a. Decisions and Rejected Alternatives

Compare deterministic CDF bounds and theoretical Q–Q coordinates
between R and Julia. Compare each engine's plotted residuals with
its own seeded report because the engines use different streams.

## 4. Files Touched

The paired scripts are in `tools/r_oracle/`. The synthetic CSV
is copied byte for byte from the earlier pinned quadrature audit.
Its generator is in `../gllvm-runtime/aghq-profile-paired-1229/pinned.R`.
The reader note is in `docs/src/diagnostics.md`.

## 5. Checks Run

The R builds returned ten byte-identical reference files. Julia
passed 34 assertions and rendered both Q–Q plots. The maximum
absolute CDF bound difference was 1.67e-6. Both scenarios returned
165 rows. The masked fit used 160 observations.

## 6. Tests of the Tests

The mask includes two isolated missing outcomes and one unit
with all outcomes missing. The checks verify the retained row IDs,
missing residuals and plot sample separately.

## 7a. Issue Ledger

This adds evidence to the residual and predictive diagnostic keys.
The assigned quadrature profile and the other unscoped keys stay open.

## 8. Consistency Audit

The R predictor exports a keyed table. Its rate agrees with the
rate used in the diagnostic CDF. Julia's plot sample matches the
sorted finite entries in its attached residual table.

## 9. What Did Not Go Smoothly

The first Julia assertion requested a Q–Q table option that the
plot does not expose. The corrected test reads the residual rows
and checks the theoretical coordinates separately.

## 10. Known Residuals

The integrated package and site checks still require the final
frozen revisions.

## 11. Team Learning

A missing position in a retained diagnostic table can coexist
with a smaller plotted sample. Testing those sizes separately
protects both contracts.

## 12. Cross-Product Coverage

This verifies unweighted log-link Poisson with one loading axis.
It does NOT cover nested quadrature, marginal simulation, or
the assigned quadrature profile.
