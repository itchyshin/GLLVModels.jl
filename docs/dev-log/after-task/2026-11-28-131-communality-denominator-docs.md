# After-task: #131, communality denominator docs (rec B)

Clarify in the user guide when to use `communality` / `correlation` (`sigma_y_site`
denominator) versus `extract_communality(level = :unit)`.

**Tests:** `test_communality_denominator_docs_131.jl` 3/3 on a `has_diag = true` Gaussian fit.

**Repair, 2026-12-22:** the section now says that `sigma_y_site` leaves out the
phylogenetic part, and that `has_diag = false` is the default, where `level = :unit` is
1.0 for every trait. The issue links are left out, because
`tools/check_reader_surface.py` rejects them on this page. No estimator change.
