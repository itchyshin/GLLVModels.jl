# Coverage holes on small validation / post-fit helpers (cursor-cloud-1128, batch 2).
# Targets src/phylo_latent_precision.jl, src/likelihood_edge_incidence.jl,
# src/optimizer_selection.jl — excluded PR #1617 trio.
using Test
using GLLVModels
using LinearAlgebra
using Optim

const _CLI = GLLVModels

@testset "phylo_latent_precision label properties (src/phylo_latent_precision.jl)" begin
  Y = [1.0 2.0; 3.0 4.0]
  phy = _CLI.PrecisionPhy(_CLI.random_balanced_tree(2; branch_length = 0.5))
  fit = _CLI.PrecisionMultivariateFit(
    [1.0, 2.0], reshape([0.4, 0.2], 2, 1), [0.1, 0.2], [0.3, 0.4],
    :explicitunique, 1, phy, [1, 2], zeros(7), -6.0, true, 1e-8, 0.1, true, 3.0,
    4, :converged, Y, ones(2, 2), size(Y), Union{String, Symbol}["trait1", "trait2"],
  )
  @test fit.species_labels == String[phy.node_labels[i] for i in phy.species_aug_id]
  @test fit.tip_labels == String[phy.node_labels[i] for i in phy.species_aug_id]
  @test :species_labels in propertynames(fit)
  @test :tip_labels in propertynames(fit)
  @test fit.species_id == [1, 2]

  @test_throws DimensionMismatch _CLI._pmv_with_labels(fit, ["a"], fit.tip_labels)
  @test_throws DimensionMismatch _CLI._pmv_with_labels(fit, fit.species_labels, ["t1"])
  wrong = copy(fit.species_labels); wrong[1] = "wrong"
  @test_throws ErrorException _CLI._pmv_with_labels(fit, wrong, fit.tip_labels)
  @test _CLI._pmv_with_labels(fit, fit.species_labels, fit.tip_labels) === fit
end

@testset "edge-incidence likelihood validation (src/likelihood_edge_incidence.jl)" begin
  tree = _CLI.edge_phy("((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.1);")
  y = randn(4, 6)
  Λ_B = 0.2 .* randn(4, 1)
  σ_eps = 0.5
  @test_throws ArgumentError _CLI.gaussian_marginal_loglik_edge_phy(
    y, Λ_B, σ_eps; phy = tree)
  ll = _CLI.gaussian_marginal_loglik_edge_phy(
    y, Λ_B, σ_eps; phy = tree, Λ_phy = reshape([0.1, -0.1, 0.05, 0.2], 4, 1))
  @test isfinite(ll)
  y_bad = randn(3, 6)
  @test_throws ArgumentError _CLI.gaussian_marginal_loglik_edge_phy(
    y_bad, Λ_B[1:3, :], σ_eps; phy = tree, σ_phy = fill(0.1, 4))
end

@testset "optimizer selection internals (src/optimizer_selection.jl)" begin
  @test _CLI._optimizer_method(nothing, Optim.LBFGS(); route = "t") isa Optim.LBFGS
  @test _CLI._optimizer_method(:lbfgs, Optim.BFGS(); route = "t") isa Optim.LBFGS
  @test _CLI._optimizer_method(:bfgs, Optim.LBFGS(); route = "t") isa Optim.BFGS
  custom = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking())
  @test _CLI._optimizer_method(custom, Optim.BFGS(); route = "t") === custom
  @test_throws ArgumentError _CLI._optimizer_method(:nelder_mead, Optim.LBFGS(); route = "t")
  @test _CLI._refuse_optimizer(nothing, "route", "slice") === nothing
  @test_throws ArgumentError _CLI._refuse_optimizer(:bfgs, "fit_x", "aghq")
  stages = _CLI.OptimizerStage[]
  res = Optim.optimize(x -> sum(abs2, x), zeros(2), Optim.LBFGS())
  _CLI._optimizer_stage!(stages, :main, Optim.LBFGS(), :forward, (; g_tol = 1e-6), res)
  rec = _CLI._optimizer_record(:lbfgs, stages; derivative = :forward)
  @test rec.actual == Optim.LBFGS
  @test length(rec.stages) == 1
  @test_throws ArgumentError _CLI._optimizer_record(:bfgs, _CLI.OptimizerStage[])
  gf = fit_gaussian_gllvm(randn(3, 10); K = 1, optimizer = :bfgs, iterations = 5)
  @test_throws ArgumentError _CLI._check_optimizer_refit(gf, "confint")
  @test _CLI._check_optimizer_refit(
    fit_gaussian_gllvm(randn(3, 10); K = 1, iterations = 5), "confint") === nothing
  @test sprint(show, rec) != ""
  @test sprint(show, stages[1]) != ""
end