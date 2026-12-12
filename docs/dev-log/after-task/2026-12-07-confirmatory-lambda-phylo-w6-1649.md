# After Task: phylogenetic-level and well-identified within-unit pins (refs #1649)

## 1. Goal

Move `miss_confirmatory_lambda` from PARTIAL toward MATCH on the three items
left open by the earlier retention pins: a phylogenetic-level confirmatory
loading pin, a within-unit case where raw Λ, ρ and the Wald SEs are
identified, and the profile skip sets. Defaults and existing pins unchanged.
No `src/` edit.

## 2. Implemented

Tests and fixtures only.

- `test/fixtures/gen_confirmatory_lambda_phylo_1649.R`, `.json`, `_Y.csv`,
  `_species.csv`: gllvmTMB `phylo_latent(species, d = 2, tree = tree)`, free
  and with `lambda_constraint = list(phy = M)` (four lower-triangle zeros),
  40 species, 2 replicates, p = 6, seed 164931. R's nlminb stops with the
  gradient near 2e-3, so the generator takes Newton steps on R's own TMB
  gradient before recording (final gradient 3e-13).
- `test/fixtures/gen_confirmatory_lambda_retention_w6_1649.R`, `.json`, CSVs:
  repeated-measures, `unique = TRUE` at both tiers, p = 6, d_B = 1, d_W = 2,
  30 units × 6, seed 164921. Records the as-fitted R numbers, the same
  quantities at Newton-polished parameters, the profile tables with skip
  reasons, a cell-seeded profile table, and a retry of the one cell R skipped
  on an iteration limit.
- `test/auto/test_confirmatory_lambda_phylo_w_1649.jl`: 23 + 66 assertions.

## 3. What the phylogenetic pin is, and is not

`fit_phylo_latent_gllvm` has no constraint keyword and
`suggest_lambda_constraint` has no phylogenetic method. So the pin is (a) the
public free fit against R's free fit, and (b) the package's phylogenetic
marginal likelihood `_precision_multivariate_nll`, minimised over the free
packed coordinates with R's four zeros held, against R's constrained fit.
That pins the likelihood kernel under confirmatory constraints. It does not
make a constrained phylogenetic fitter a Julia capability.

## 4. Numbers (comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`)

Phylogenetic, free fit (public fitter): logLik 3.7e-12, sigma_eps 1.3e-9,
intercepts 1.8e-6, Λ 3.7e-7, ΛΛ' 8.5e-7, raw SE 4.8e-6.
Phylogenetic, constrained (kernel): logLik 1.9e-12, sigma_eps 2.2e-10,
intercepts 2.5e-7, Λ 7.9e-9, ΛΛ' 1.8e-8, raw SE 4.5e-6; LR statistic
1.0582618175 vs 1.0582618175 (1e-11); objective at R's estimates 1.3e-12.

Within-unit p = 6, against the polished R values: logLik 6.7e-9, Λ_B 2.8e-8,
Λ_W 7.3e-9, Σ_B 6.5e-8, Σ_W 2.0e-6, unit ρ 2.2e-8, unit SE 1.6e-7, unit
salience 1.8e-7, within-unit Wald ρ 9.3e-7, SE 1.8e-7, salience 1.9e-6; the
profile LRs of both tiers inside the comparator; masks, pin counts and notes
identical.

Against the as-fitted R values (looser R convergence), Λ_B differs by 1.6e-4,
Σ_B 3.5e-4, unit Wald SE 1.8e-5 and one within-unit salience entry 3.4e-5:
outside the comparator. They are R's stopping tolerance, not the model: the
polished block removes them.

## 5. Skip sets

Within-unit: both engines skip exactly cell (1,1) (R `pdHess FALSE`; Julia
information matrix singular, eigenvalues -3e-7 to 490), tested 10 each.
Unit: R's own table skipped (6,1) with `convergence 1` (iteration limit on a
jittered start) and Julia tested all 6; the same R refit under the baseline
control converges and its LR 8.701884 matches Julia's 8.701881. The skip is a
start artefact on R's side, so the skip counts are not asserted equal there.

## 6. Open

- A constrained phylogenetic fitter, and a phylogenetic `suggest_lambda_constraint`
  method, are not in the package (DECISIONS in the PR comment).
- Not run: full `Pkg.test()`.
