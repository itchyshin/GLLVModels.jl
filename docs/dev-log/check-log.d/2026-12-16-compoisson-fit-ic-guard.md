# COM-Poisson fitted-object IC guard

- Julia 1.13.4, one Julia and BLAS thread. All 109 focused assertions passed, including 19 direct fit-object controls.
- The original type returned generic IC values and failed ten new assertions. AIC, AICc and BIC now raise a scoped blocked-CV error. Ordinary structured fit IC and nominal COM-Poisson count, coefficients, observations and likelihood checks passed.
- The ranking, likelihood, and optimizer paths were byte-identical to the preceding G77 schema commit. No new fold fits ran. See the [after-task report](../after-task/2026-12-16-compoisson-fit-ic-guard.md).
