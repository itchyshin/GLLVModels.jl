# #1284: a Gaussian fit at a Heywood boundary is not reported as converged. Traits on very
# different scales with one shared σ_eps push the large-scale trait into the latent variable
# (communality near 1) and the noise of the others into σ_eps.

using GLLVModels, Test, Random, StableRNGs, Distributions

@testset "Normal Heywood status (#1284)" begin
    rng = StableRNG(1284)
    p, n = 9, 276
    # Eight same-scale traits with a weak factor, one trait on a ~100x larger scale.
    λ = [0.15, -0.1, -0.08, 0.1, -0.14, 0.02, -0.04, 0.0, 0.19]
    η = randn(rng, 1, n)
    Y = λ * η .+ randn(rng, p, n)
    Y[8, :] .= 90 .* Y[8, :] .+ 250

    fit = @test_logs (:warn, r"Heywood.*trait 8") match_mode = :any fit_gllvm(Y; family = Normal(), K = 1)
    @test fit.converged == false
    @test convergence_status(fit) === :boundary
    @test boundary_params(fit) == [(name = "trait 8", kind = :heywood)]
    @test heywood_traits(fit) == [8]

    # Control: same-scale data (no Heywood) stays converged, no warning.
    Yc = λ * η .+ randn(rng, p, n)
    fitc = @test_logs min_level = Base.CoreLogging.Warn fit_gllvm(Yc; family = Normal(), K = 1)
    @test convergence_status(fitc) === :converged
    @test fitc.converged
    @test isempty(heywood_traits(fitc))
    @test isempty(boundary_params(fitc))

    # The same rule on the routes that are not finished by the exact fitter.
    mask = trues(p, n)
    mask[1, 1:5] .= false
    fitm = @test_logs (:warn, r"Heywood.*trait 8") match_mode = :any fit_gllvm(
        Y; family = Normal(), K = 1, mask = mask)
    @test !fitm.converged
    @test isfinite(fitm.logLik)
    @test convergence_status(fitm) === :boundary
    @test heywood_traits(fitm) == [8]

    # A loading ridge does not exempt a fit from the rule.
    Y0 = Y .- vec(sum(Y; dims = 2) ./ n)
    for ridge in (1e6, 2.0)
        fitr = @test_logs (:warn, r"Heywood.*trait 8") match_mode = :any fit_gaussian_gllvm(
            Y0; K = 1, loading_ridge = ridge)
        plain = fit_gaussian_gllvm(Y0; K = 1, loading_ridge = ridge, _flag_limits = false)
        @test !fitr.converged
        @test plain.converged
        @test fitr.logLik == plain.logLik && fitr.pars.Λ == plain.pars.Λ
        @test convergence_status(fitr) === :boundary
        @test boundary_params(fitr) == [(name = "trait 8", kind = :heywood)]
        @test heywood_traits(fitr) == [8]
        @test fitr.convergence.penalized
        @test fitr.convergence.objective < fitr.convergence.logLik
    end
    # the code in the `ridge_path` table is the optimiser's own
    path = @test_logs min_level = Base.CoreLogging.Warn ridge_path(Y0; K = 1, tau = [2.0, Inf])
    @test all(==(0), path.convergence)

    # A bootstrap refit at the limit is a draw like any other: kept, and no warning.
    refit = @test_logs min_level = Base.CoreLogging.Warn GLLVModels._gaussian_bootstrap_refit(
        Y .- vec(sum(Y; dims = 2) ./ n); K = 1)
    @test refit.converged
    @test heywood_traits(refit) == [8]
end
