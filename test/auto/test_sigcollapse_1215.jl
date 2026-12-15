using Test, GLLVModels, Random, LinearAlgebra, Distributions

# A scale with no residual to describe (one site, or constant responses) has no
# maximum: the likelihood rises without bound as it goes to zero, and the optimiser's
# zero-length last step reads as converged. The delta-lognormal, per-species-variance
# Gaussian and REML fitters used to return `converged = true` with a scale of 1e-8 to
# 1e-300 and a huge log-likelihood. They now return the same numbers with
# `converged = false` and one warning. Interior fits are untouched.
@testset "scale collapse is not reported as converged (delta-lognormal, pervar, REML)" begin
    # --- delta-lognormal
    w = r"ran towards zero"
    Y1 = 0.5 .+ rand(MersenneTwister(1), 5, 1)
    f = @test_logs (:warn, w) fit_gllvm(Y1; family = DeltaLogNormal(), K = 0)
    @test !f.converged
    @test minimum(f.σ) < 1e-6
    f = @test_logs (:warn, w) fit_gllvm(fill(0.7, 4, 30); family = DeltaLogNormal(), K = 1)
    @test !f.converged
    # not collapsed: ordinary data, with zeros
    Yo = exp.(0.3 .* randn(MersenneTwister(2), 4, 40)); Yo[rand(MersenneTwister(3), 4, 40) .< 0.2] .= 0.0
    g = @test_logs fit_gllvm(Yo; family = DeltaLogNormal(), K = 1)
    @test g.converged && minimum(g.σ) > 0.05

    # --- per-species-variance Gaussian
    f = @test_logs (:warn, w) match_mode = :any fit_gllvm(fill(0.7, 4, 30); family = Normal(), K = 1, pervar = true)
    @test !f.converged
    Yc = randn(MersenneTwister(3), 4, 30); Yc[2, :] .= 0.7
    f = @test_logs (:warn, w) match_mode = :any fit_gaussian_pervar_gllvm(Yc; K = 1)
    @test !f.converged
    Yp = randn(MersenneTwister(4), 6, 60)
    g = @test_logs fit_gaussian_pervar_gllvm(Yp; K = 1)
    @test g.converged

    # --- REML
    X = ones(4, 1, 2); X[:, 1, 2] .= [1.0, 2, 3, 4]
    f = @test_logs (:warn, w) fit_gaussian_reml(randn(MersenneTwister(3), 4, 1), X; K = 1)
    @test !f.converged
    Xo = ones(4, 30, 2); Xo[:, :, 2] .= randn(MersenneTwister(5), 4, 30)
    g = @test_logs fit_gaussian_reml(randn(MersenneTwister(6), 4, 30) .+ 0.5 .* Xo[:, :, 2], Xo; K = 1)
    @test g.converged && g.σ_eps > 0.1
end
