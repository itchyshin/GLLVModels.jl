# After task: AI-REML is the default search of `fit_gaussian_reml` (#2172)

Date: 2026-12-30. Branch `claude/reml-default-aireml`, from main `a5dfb3a09a`. PR 1 of the plan in
`docs/dev-log/plans/2026-12-30-aireml-general.md`, approved by Shinichi on 30 December 2026.

## 1. Goal

Use the faster search by default. The model, the REML criterion and ML elsewhere do not change.

## 2. What changed

- `src/reml.jl`: `algorithm = :ai_reml` is the default; the help text says so and explains `iterations` and fits without a maximum.
- `test/auto/test_reml_default_search.jl` (new): the default is AI-REML, `:lbfgs` can still be asked for, both agree, and the bridge uses the new route.
- Tests and benchmarks that used the default to mean L-BFGS now name it. Without this, `test_aireml_2172.jl` would have compared AI-REML with itself.
- `bench/reml_default/compare.jl` (new), two news fragments, `docs/design/capability-status.md`.

## 3. Rules, fixed before the run

On 1,000 random designs: at least 99% of AI-REML fits finish without L-BFGS; none that both call converged is lower than L-BFGS by more than 1e-6; at every converged AI-REML fit, the slope by automatic differentiation predicts a gain below 1e-6.

## 4. Result

| 1,000 designs | Count |
|:--|--:|
| both converged | 947 |
| only AI-REML converged | 53 |
| only L-BFGS converged | 0 |
| AI-REML needed L-BFGS to finish | 1 |
| AI-REML lower by more than 1e-6 | 0 |
| AI-REML higher by more than 1e-6 | 5 |
| slope not zero | 0 |

195 of the designs have trait intercepts only and use the closed form. In 207 of the 208 without fixed effects the start is already the optimum. The other 597 exercise the search.

Median time per fit was about 0.45 ms against 5.5 to 6.1 ms, with a median ratio of 8.5 to 10.1 (four runs of 250 designs, 3 to 15 traits, one Mac, four processes at once). AI-REML was slower in 209 designs.

A further 400 designs (trait scales differing by up to 10, 100 and 1,000, and 3 to 6 sites) all converged under both, none lower.

## 5. Tests

- Mac, Julia 1.13.5: the 20 test files that touch this fitter or the bridge's REML route pass, after the correction to `test_aireml_2172.jl`.
- Full suite: on Totoro at `61ed74ad9`. Julia 1.10: all 8 parts pass. Julia 1.13: 6 of 8 pass; parts 2 and 6 fail 5 checks (`test_spdekappa_1215.jl`, `test_bridge_gaussian_offset.jl:73`). The same parts of `main` (`a5dfb3a09a`) on the same machine fail the same checks with the same values. Both files pass when run alone. Later commits change help text, notes and one test only.

## 6. Independent review

One fresh reviewer tried to break the change and found no blocker. Its points on contradictory text, `iterations` and a bridge test that could not fail are fixed here. It also showed that the comparison script fails with a search that always claims success and with one that drops T/2, but passes with one wrong AI matrix; the dense checks in `test_aireml_2172.jl` cover that.

## 7. Limits

- Both searches find a local maximum. In 6,000 small, hard designs the reviewer found one (6 traits, 5 sites, 3 axes) where the default stopped at a lower one than L-BFGS, 5.19 against 9.89.
- Data without a REML maximum now give `converged = false`, sometimes with `-Inf` and `NaN`, where L-BFGS often stopped with an error. On such data the bridge can still stop with an error when it computes scores, as before.
- `docs/src/roadmap.md` still calls AI-REML future work. Pull request 2299 edits that file, so it is left alone.
- The R side of the bridge was not run.
