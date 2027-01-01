using GLLVModels, Test, Random, Distributions

# Exactly constant responses leave a dispersion parameter nothing to describe: the
# likelihood rises without bound as a Gamma shape or a Beta precision runs up, or a
# lognormal log-scale sigma runs down, and the optimiser's zero-length last step reads
# as converged. The fits keep their numbers and now report `converged = false` with one
# warning that names the parameter. Ordinary data are untouched.
@testset "constant responses: dispersion past its bound is not converged (gamma, beta, lognormal)" begin
    w = r"ran past the bound"
    f = @test_logs (:warn, w) fit_gamma_gllvm(fill(5.0, 5, 60); K = 1)
    @test !f.converged
    @test f.α > 1e12
    f = @test_logs (:warn, w) fit_beta_gllvm(fill(0.4, 5, 60); K = 1)
    @test !f.converged
    @test f.φ > 1e12
    # the Gaussian fit inside also warns about the constant rows (refs #1568), so match any
    f = @test_logs (:warn, w) match_mode = :any fit_lognormal_gllvm(fill(5.0, 5, 60); K = 1)
    @test !f.converged
    @test f.σ < 1e-12

    # the X_lv (predictor on the latent variable) routes of Gamma and Beta take the same check
    Xlv = reshape(randn(MersenneTwister(12), 60), 60, 1)
    f = @test_logs (:warn, w) match_mode = :any fit_gamma_gllvm(fill(5.0, 5, 60); K = 1, X_lv = Xlv)
    @test !f.converged
    @test f.α > 1e12
    f = @test_logs (:warn, w) match_mode = :any fit_beta_gllvm(fill(0.4, 5, 60); K = 1, X_lv = Xlv)
    @test !f.converged
    @test f.φ > 1e12

    # ordinary data: no warning, converged, dispersion well inside the bounds
    rng = MersenneTwister(11)
    Yg = rand(rng, Gamma(4.0, 0.5), 5, 80)
    g = @test_logs fit_gamma_gllvm(Yg; K = 1)
    @test g.converged && g.α < 1e6
    Yb = rand(rng, Beta(4.0, 6.0), 5, 80)
    g = @test_logs fit_beta_gllvm(Yb; K = 1)
    @test g.converged && g.φ < 1e6
    Yl = exp.(0.5 .* randn(rng, 5, 80) .+ 1.0)
    g = @test_logs fit_lognormal_gllvm(Yl; K = 1)
    @test g.converged && g.σ > 0.1
end
