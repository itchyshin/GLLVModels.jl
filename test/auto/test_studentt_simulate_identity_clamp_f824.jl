# simulate(::StudentTFit) and the Student-t bootstrap simulator used the link-blind
# `_clamp_eta(η)`, which caps the linear predictor at ±30 for every link. A Student-t
# fit uses the identity link, so the predictor is the location itself: every draw for a
# trait whose location lies outside [-30, 30] was centred on ±30 instead. The fitter and
# the marginal already use the link-aware clamp (#1154).
using Test, GLLVModels, Random, Statistics, Distributions

@testset "Student-t simulate: identity-link location is not capped at ±30 (f8-24)" begin
    rng = MersenneTwister(20261214)
    p, n = 4, 80
    Λ = reshape([0.6, -0.4, 0.5, 0.3], p, 1)
    Y = Λ * randn(rng, 1, n) .+ 0.7 .* rand(rng, TDist(5.0), p, n)
    fit = fit_studentt_gllvm(Y; K = 1, nu = 5.0)
    @test fit.link isa IdentityLink

    # The same fit moved to locations far outside [-30, 30]: a location model, so every
    # draw must move by exactly the shift.
    shift = [100.0, -75.0, 31.0, 0.0]
    moved = GLLVModels.StudentTFit(fit.β .+ shift, fit.Λ, fit.ν, fit.σ, fit.link, fit.loglik,
                                   fit.converged, fit.iterations, fit.hessian,
                                   fit.disp_group, fit.estimated_nu, fit.nu_boundary)

    Y0 = simulate(fit, 400; rng = MersenneTwister(7))
    Y1 = simulate(moved, 400; rng = MersenneTwister(7))
    @test all(isfinite, Y1)
    @test Y1 ≈ Y0 .+ shift
    # Sample medians sit at the fitted locations (the median is robust to the t tails).
    @test maximum(abs.(vec(median(Y1; dims = 2)) .- moved.β)) < 0.5

    # Parametric-bootstrap simulator behind confint(fit, Y; method = :bootstrap).
    B0 = GLLVModels._family_ci(fit, Y).simulate(MersenneTwister(11))
    B1 = GLLVModels._family_ci(moved, Y .+ shift).simulate(MersenneTwister(11))
    @test size(B1) == size(Y)
    @test B1 ≈ B0 .+ shift

    # Per-trait scale and per-trait fixed df take the same path.
    fitp = fit_studentt_gllvm(Y; K = 1, nu = 5.0, disp_group = :species)
    movedp = GLLVModels.StudentTFit(fitp.β .+ shift, fitp.Λ, fitp.ν, fitp.σ, fitp.link,
                                    fitp.loglik, fitp.converged, fitp.iterations, fitp.hessian,
                                    fitp.disp_group, fitp.estimated_nu, fitp.nu_boundary)
    @test simulate(movedp, 50; rng = MersenneTwister(3)) ≈
          simulate(fitp, 50; rng = MersenneTwister(3)) .+ shift
end
