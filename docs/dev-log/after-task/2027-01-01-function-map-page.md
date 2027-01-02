# R and Julia function map page

**Scope.** Documentation only: `docs/src/r-julia-api-map.md`, its Vue table and JSON data. The navigation line is left out for now, because changing `docs/make.jl` starts the full test suite; it is to be added with the main parity merge.

**Source.** The map was built from the development commit `ca8db3c1b` (not merged) against gllvmTMB `217a2e6b3408`.

**Marking.** Julia objects were checked with `isdefined` and `names` on `main` at `44f67eb2d` (50 of 184 are not defined). Keyword names were compared with `Base.kwarg_decl`. Formula terms were checked by calling the quoted `gllvm` method and reading its accepted terms. Rows that fail any of these are marked. Internal decision references and development-log paths were removed from the data.

**Not checked.** The comparison tests were not re-run on `main`; an unmarked row means the call was found there, not that its results were reproduced. Keyword values and fit-class methods were not exercised.

**Follow-up.** Regenerate the data when the development branch merges, and remove the notice and markings then. That branch adds the same paths, so expect a conflict and keep the regenerated files.
