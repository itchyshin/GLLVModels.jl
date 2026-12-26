# Named COM-Poisson blocked rank selector

Private branch based on 27b0aff5. Julia 1.13.4 and Optim 1.13.3 ran on one Julia and BLAS thread.

- Focused package run passed 19 objective checks and 37 selector controls. The checked shortcut retained fold counts and withheld the winner on intentional zero-iteration failures.
- One `(phy=0, tip=1)` user-entry candidate scored four clade folds, each with 858 training and 286 held counts, and returned a full-data fit with 1,144 measured responses.
- The total held loss was 1710.1318376485476. Maximum fitted held-score gap against the frozen R references was 1.1746e-8, including exact G68 agreement for fold 1. Full run 361.84 seconds.
- Source identities, exact commands and boundaries appear in the [after-task report](../after-task/2026-12-16-structured-compoisson-selector.md).
