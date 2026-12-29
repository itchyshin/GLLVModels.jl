# Paired count example layouts and the legacy phylogenetic covariance term

## 1. Goal

Show the tested long formulas alongside the wide Poisson, grouped binomial
and zero-truncated NB2 examples. Verify the old R `gr` spelling against the
ordinary Julia common-variance formula.

## 2. Implemented

The three guide sections stack the same observations into labelled long data.
The binomial example combines a single-trial response with two grouped
responses. The truncated NB2 long example requests response-specific dispersion
and separately reports the underlying rate and positive-count mean.
The legacy R proof uses the supplied covariance under both historical placements.

## 3a. Decisions and Rejected Alternatives

Keep the wide masking discussion and the exact complete-data companions.
The grouped long example requires measured rows with positive trial totals.
Retain the existing heading anchors. For a legacy R model that
fits, compare the modern Julia formulas using the same group covariance and
its own row labels.

## 4. Files Touched

`docs/src/gllvmtmb-parity.md` contains the new long calls.
`tools/r_oracle/gr_legacy_public.{R,jl}` records the legacy proof.
The inventory records this scoped alias under the pinned R `gr` key.

## 5. Checks Run

Twelve example blocks ran in six fresh R and Julia sessions. All six standalone
examples rendered. Point predictions were compared at 400 Poisson, 300 binomial
and 240 truncated NB2 unit and response keys. Maximum cross-language
differences were 1.19e-4, 5.35e-7 and 1.86e-7 respectively. The maximum
wide-to-long likelihood difference within either language was 5.30e-11.

The legacy proof passed 45 Julia checks across the two covariance placements
and two modern layouts. The maximum likelihood difference was 4.84e-13 on 256
measurements. Pinned R and Julia agreed on the key-aligned group covariance
within 8.89e-16. Julia's shared response-variance difference was below 4.36e-9.

The strict Julia site passed 39 pages and 25 navigation targets. All three updated sections include both layouts in R and Julia, with the prior Poisson and binomial navigation anchors intact.

## 6. Tests of the Tests

Match predictions by unit and response before comparing values.
A separate binomial check compares success and trial counts, so rebuilding
the single-trial margin incorrectly changes the test outcome.
For the legacy group fit, incompatible supplied matrices must fail before
fitting. Equal term-level and global inputs use the same measured groups.

## 7a. Issue Ledger

The inventory has 1,220 scoped cases on 271 of 284 keys.
Removing any checked export or S3 row remains detectable.
Pinned R revision 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia base f2655ddc089f1619e3d5a03acbbef1c1f2571f16 with local changes.

## 8. Consistency Audit

The R site has 369 rendered pages. Its 380 checked runtime sources, help pages,
vignette inputs and site configuration match the local naming candidate.
The updated Julia guide uses `response` and `unit` consistently.
The reviewed Jev pilot classified 30 blind public help pages with 30 agreements,
compared with 23 for a keyword rule. The follow-up agreed on 48 of 49 reviewed
pages, compared with 39 for the keyword rule. It missed a documented mesh
refusal scored as uncertain and caught in review. Total API cost was $0.007518.
The temporal ordination option identified by this audit is a separate fit test.

## 9. What Did Not Go Smoothly

Pinned R's help describes a global-first covariance rule for the old term.
The checked fitter actually refuses different term and global matrices.
Its wide legacy call also warns about the unused grouping argument and then
fails when resolving the old internal term. The modern formulas fit both
layouts.

## 10. Known Residuals

The three examples cover their checked complete-data fits. They do not imply
agreement for all missing-data predictions, covariance structures or dispersion
models. The older qualified Julia marker retains its agreed visibility.
The full Julia suite and the figure draft overlap remain separate checks.

## 11. Team Learning

A seeded or fitted comparison becomes informative only after the same row
and response are identified. Match the covariance provider as well as the
likelihood when comparing a historical covariance term.

Memory receipt: D-392, D-377, D-394, and the local GLLVM AGENT_LOG entry.
Golden Set: stable guide anchors, mixed trials, two count estimands and
legacy covariance placement.

## 12. Cross-Product Coverage

The label `does NOT cover` applies to arbitrary count-model extensions,
broader legacy formula grammar, or DRM.
