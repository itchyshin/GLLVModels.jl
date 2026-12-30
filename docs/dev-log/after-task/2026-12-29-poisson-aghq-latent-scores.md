# Saved Poisson quadrature latent scores

## 1. Goal

Read conditional unit modes directly from an ordinary Poisson
quadrature fit and compare them with pinned R.

## 2. Implemented

The one-argument Julia `getLV` and `extract_latent_scores` methods
read the saved unit modes. The named matrix view takes the original
unit labels when supplied. The existing matrix-argument method still
accepts response data.

## 3a. Decisions and Rejected Alternatives

The fitted quadrature object retains conditional modes. It does not
supply a joint score covariance. The accessor returns point modes
and refuses score standard errors. The tested rule uses no rotation.

## 4. Files Touched

The accessors are in `src/r_api_extractors.jl`. The paired scripts
are in `tools/r_oracle/` and use the retained synthetic Poisson
fixture. The post-fit reference shows the ordinary labeled call.

## 5. Checks Run

Both R builds gave byte-identical score tables. Julia passed 27
assertions. After aligning the loading sign, the maximum score
difference was 1.99e-6. Both engines returned a zero mode for
the fully unmeasured unit and refused standard errors.

## 6. Tests of the Tests

Check the score row keys and align the loading sign before comparing
point modes. The masked fit leaves an entire unit without a measured
response. Its conditional mode is zero in both packages. Mutating
a returned Julia matrix does not affect a subsequent extraction.

## 7a. Issue Ledger

This adds scopes to the latent-score extractor and the `getLV` key.
The assigned quadrature profile remains open.

## 8. Consistency Audit

The one-argument scores agree with the existing explicit-data Julia
accessor. The observation tier is absent. The named view requires
distinct labels supplied in training order.

## 9. What Did Not Go Smoothly

Julia's ordinary one-argument accessor was missing for this fitted
type. The paired checks now exercise that entry point directly.

## 10. Known Residuals

The integrated package and site checks still require the final
frozen revisions.

## 11. Team Learning

Score parity needs a common unit key order and a loading sign anchor.
Neither the likelihood nor the score magnitudes establish those.

## 12. Cross-Product Coverage

This verifies point modes on complete and masked rank-one Poisson
quadrature fits. It does NOT cover nested quadrature, score uncertainty
or rotated reports.
