# After task: `test_fix_1107.jl` gave a different result on different CPUs

Date: 2026-12-28. Base `75a7a9e13`.

## What changed

- `test/test_fix_1107.jl`: assertions that depended on where the optimiser stopped are replaced.
- `src/families/gaussian_pervar.jl`: the step after the masked search (coefficients, named error, rescued-boundary flag) moved unchanged into `_pervar_masked_endpoint`, so it can be tested at fixed points. No fit result changes.

## Cause

On a trait seen at two or three sites the unique variance runs to zero and the end point of the search depends on rounding. OpenBLAS picks its kernel from the CPU, so the same data gave the named error on one runner and a fit on another. The code under test was unchanged between the passing run 52212180961 and the failing run 52214485090.

The removed assertion `!(fit.converged && vanished)` was the same fault waiting: it holds only for rescued searches, and whether a search is rescued also depends on the CPU. It failed for some layouts on other kernels and versions, for example `(3, 2, 3)` on Julia 1.13.5 with the Haswell kernel and bounds checks off.

## Evidence

Totoro, Linux x86_64, one thread per process: 82 of 82 runs pass (1.10.14, 1.12.6, 1.13.5; kernels SkylakeX, Haswell, Zen, Sandybridge, Nehalem, Prescott; bounds checks `yes` and `auto`). Mac, Julia 1.13.5: the file passes, and twelve related test files pass with bounds checks on. Three deliberate faults each fail the new tests on 1.10.14.

## Limits

- Not run: the full test suite, the Documenter build, JET, Windows, GitHub's own runners.
- Kernels were forced with `OPENBLAS_CORETYPE` on one AMD EPYC 9655; this is not a run on each CPU.

## Open question, not changed here

A masked fit whose search was not rescued can report `converged = true` with a unique variance at zero, and on the same data another CPU reports `converged = false`. #1866 already listed the first half as not covered (#736, draft #1297).
