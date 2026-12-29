# Seeded temporal bootstrap

## 1. Goal

Let ordinary Julia temporal bootstrap calls reuse the pinned R seed
sequence on checked standalone Gaussian AR1 and OU fits.

## 2. Implemented

Pass `rule = :gllvmtmb` and an integer `seed` to
`bootstrap_temporal` for the paired sequence. Julia uses the same
seed selection and normal innovations, then refits each simulated
panel with its own fitter. The default uses Julia's existing stream.

## 3a. Decisions and Rejected Alternatives

Retain the native bootstrap entry point and its result fields. The
explicit rule selects only the random streams. It uses the existing
temporal simulation and refit code, including the fit status and error
columns. The guide promises a paired sequence for a supplied seed.

## 4. Files Touched

The implementation is in `src/temporal_methods.jl` and
`src/r_api_temporal_bootstrap.jl`. The paired oracle and native tests
exercise the public call. The README, temporal guide and parity guide
link to the paired example.

## 5. Checks Run

All 43 paired and 15 native checks passed. The original R fixture and
the response naming candidate matched byte for byte. Both guide blocks
ran in fresh processes. Their AR1 persistence estimates differ by
1.41e-6. The local Julia site passed 39 rendered pages and 25 navigation targets. Both temporal bootstrap examples render.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local changes.

## 6. Tests of the Tests

Compare replicate seeds, simulated panels and refits independently.
Check 70,000 selected seeds against R and check the caller's RNG state
after the public call. Exercise both integer occasions and elapsed time.

## 7a. Issue Ledger

One scoped case brings the inventory to 1,156 cases on 230 of 284
keys. The pinned inventory and both deletion controls passed.

## 8. Consistency Audit

All six AR1 and OU refits converged. The time estimates from the
independently simulated panels agree within 6.37e-5. On identical
simulated responses the refit objectives agree within 3.45e-9.
The installed R help for this existing entry point remains available.

## 9. What Did Not Go Smoothly

The initial R pilot passed the formula and control by variable. The
saved bootstrap refit could not replay that call in the fixture. The
generator now uses literal formulas and controls and checks each
refit's convergence and error field.

## 10. Known Residuals

Independent fitting can produce slightly different simulated panels
with the same innovations. Replicated and dependent fits remain
outside this check. The full package suite remains pending.

## 11. Team Learning

An exact seed stream and close fitted estimates answer different
questions. Compare objectives on the same generated observations to
check the refit separately from differences in fitted simulation inputs.

Memory receipt: D-392 and the local 2026-12-28 AGENT_LOG entry.
Golden Set: independent Gaussian AR1 and OU, three public bootstrap
replicates per fixture, stream state and native refusal checks.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to replicated and dependent
temporal models, non-Gaussian responses and bootstrap calibration.
