# Internal structured COM-Poisson rank fit

Private branch based on `b076f48d0a104ddc363654c636f55bea4c223cc4`. Julia 1.13.4, Optim 1.13.3 and one Julia/BLAS thread. NLopt was absent.

- The new package test passed 19 fixed controls and 11 opt-in trained clade checks. The optional fixture used the unfitted G64 starting constants and derived masking.
- The trained `(0,1)` fold kept 858 training and 286 held measurements and set `tip` trait 1 variance to zero. Held log score was -438.11871514543896.
- The post-fit readback matched the raw coordinates and final reported score and active-face diagnostics to G64. Six native mode refusals are recorded.
- Related source hashes, raw output and exact commands are recorded in the [private after-task report](../after-task/2026-12-16-structured-compoisson-rank.md). Full package checks remain open for the wider gate.
