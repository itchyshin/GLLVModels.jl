# After task | Report why structured candidates failed

A candidate with comparable likelihood and parameter counts can still
be ineligible when its optimizer fails. The attempt row now uses the
optimizer stopping reason and gradient norm when the fit exposes them.
A family-specific diagnostic still takes precedence. Fits without those
fields receive an explicit convergence message.

Rank choices and score arithmetic follow the existing eligibility rules.
The forced-failure checks confirm that the row stays visible, its
likelihood is retained, and the grid with no eligible candidate returns
no winner. The masked Gaussian checks also compare the reported reason
between explicit and inferred masks. The Delta checks confirm that the
family-specific maximum-outer-gradient message is preserved.

The fallback assertion fails on the starting revision `3c2baab9`.
After the change the focused slices pass 28 grid assertions, 28
measured Gaussian assertions and eight Delta assertions using one
Julia thread and one BLAS thread on Julia 1.12.6. The complete package
suite remains part of cumulative qualification.
