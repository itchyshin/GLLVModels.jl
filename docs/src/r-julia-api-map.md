# Find a gllvmTMB call in Julia

!!! warning "Development version"
    This table describes the development version of GLLVModels.jl, which is being merged and is not yet in its main version. Rows marked "In the next version" or "Partly in the next version" use a Julia call, option or formula term that the main version does not fully have yet. All test results listed here were obtained with the development version. They have not been re-run on the main version, including for unmarked rows, and most of the test files named below are not yet public. The results will be refreshed at the merge. The two packages are not identical: each row records only what was compared.

Start with [a paired workflow](gllvmtmb-parity.md). Use `gllvmTMB(...)` in R
and `gllvm(...)` in Julia. For a fitted model, use ordinary methods such as
`coef`, `confint` and `predict`. The R `logLik(fit)` method
maps to Julia's `loglikelihood(fit)`.

The comparison uses gllvmTMB `217a2e6b3408`. There are 284 inventory
entries and 1,440 recorded cases. An R class under a name identifies the
registered method. Expand each row to see its cases, the Julia call used in
each, any agreed difference and the test file names.

## Function map

```@raw html
<script setup>
import FunctionMap from './assets/FunctionMap.vue'
import mapRows from './assets/gllvm-function-map.json'
</script>
<FunctionMap :rows="mapRows" r-package="gllvmTMB" julia-package="GLLVModels.jl" />
```
