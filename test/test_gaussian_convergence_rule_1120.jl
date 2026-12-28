# The converged rule for Gaussian fits: the first match wins, in the order
# not_converged, boundary, degenerate, converged.
using GLLVModels, Optim, Test, Random, StableRNGs, Distributions

function _heywood_fixture_1120()
    rng = StableRNG(1284)
    p, n = 9, 276
    λ = [0.15, -0.1, -0.08, 0.1, -0.14, 0.02, -0.04, 0.0, 0.19]
    η = randn(rng, 1, n)
    Y = λ * η .+ randn(rng, p, n)
    Y[8, :] .= 90 .* Y[8, :] .+ 250
    return Y
end

@testset "convergence_status order (#1120)" begin
    Y = _heywood_fixture_1120()
    fit = redirect_stderr(devnull) do
        fit_gllvm(Y; family = Normal(), K = 1)
    end
    @test convergence_status(fit) === :boundary
    # Optimiser did not finish AND a parameter is at a boundary: not_converged wins.
    # Fake an optimiser that stopped without converging, keeping the Heywood pars.
    res_bad = Optim.optimize(x -> sum(abs2, x), [1.0], Optim.NelderMead(),
                             Optim.Options(iterations = 1))
    @test !Optim.converged(res_bad)
    fit_nc = GllvmFit(fit.model, fit.pars, fit.logLik, fit.n_iter, false, res_bad,
                      fit.cputime, fit.integration, fit.optimizer_info)
    @test !isempty(boundary_params(fit_nc))
    @test convergence_status(fit_nc) === :not_converged
end

@testset "convergence_status :degenerate (#1120)" begin
    # A direction the objective does not depend on is found whatever its scale.
    @test !GLLVModels._gaussian_curvature_pd(x -> (x[1] + x[2])^2, [0.0, 0.0])
    @test !GLLVModels._gaussian_curvature_pd(x -> x[1]^2 - x[2]^2, [0.0, 0.0])
    @test GLLVModels._gaussian_curvature_pd(x -> x[1]^2 + 1e-8 * x[2]^2, [0.0, 0.0])

    # Well-conditioned fit with the data supplied: Hessian is PD, status stays :converged.
    rng = StableRNG(11)
    p, n = 6, 150
    Λ = [0.8 0.5 0.3 0.6 0.4 0.7]'
    Y = Λ * randn(rng, 1, n) .+ randn(rng, p, n)
    fit = fit_gllvm(Y; family = Normal(), K = 1)
    @test convergence_status(fit) === :converged
    @test convergence_status(fit; y = Y) === :converged

    # A boundary fit is never read as degenerate, even when y is supplied.
    Yh = _heywood_fixture_1120()
    fith = redirect_stderr(devnull) do
        fit_gllvm(Yh; family = Normal(), K = 1)
    end
    @test convergence_status(fith; y = Yh) === :boundary
end

@testset "max gradient at the reported optimum (#1120)" begin
    # Well-conditioned Gaussian fixture: the fit's own objective has a near-zero gradient at the
    # reported optimum, relative to max(1, |nll|) (unit-free, as the converged rule requires).
    rng = StableRNG(21)
    p, n = 6, 300
    Λ = [0.8 0.5 0.3 0.6 0.4 0.7]'
    Y = Λ * randn(rng, 1, n) .+ randn(rng, p, n)
    fit = fit_gllvm(Y; family = Normal(), K = 1)
    @test convergence_status(fit; y = Y) === :converged
    nll = GLLVModels._confint_reconstruct_nll(fit, Y, nothing, nothing)
    θ̂ = fit.pars.θ_packed
    g = GLLVModels.ForwardDiff.gradient(nll, θ̂)
    @test all(isfinite, g)
    @test maximum(abs, g) / max(1.0, abs(nll(θ̂))) <= 1e-3
end

@testset "convergence_status(fit; y) uses the model of the fit" begin
    rng = StableRNG(31)
    p, n = 6, 80
    Λ = [0.8 0.5 0.3 0.6 0.4 0.7]'
    E = Λ * randn(rng, 1, n) .+ 0.6 .* randn(rng, p, n)
    X = randn(rng, p, n, 2)
    Y = E .+ 0.8 .* X[:, :, 1]
    fit = fit_gaussian_gllvm(Y; K = 1, X = X)
    @test fit.converged
    @test confint(fit, Y; X = X).pd_hessian
    @test convergence_status(fit) === :converged
    @test convergence_status(fit; y = Y, X = X) === :converged
    # without X the Hessian would be that of another model
    @test_throws r"this fit has covariates.*Pass `X` too" convergence_status(fit; y = Y)
    @test_throws ArgumentError convergence_status(fit; y = Y, X = X[:, 1:70, :])
    # a mask or an offset is stored in the fit together with the covariates
    mask = trues(p, n); mask[2, 1:3] .= false
    fitm = fit_gaussian_gllvm(Y; K = 1, X = X, mask = mask)
    @test convergence_status(fitm; y = Y) === :converged

    # a phylogenetic block needs its matrix
    S = [i == j ? 1.0 : 0.5 for i in 1:p, j in 1:p]
    Yp = E .+ [0.9, -0.7, 0.4, 1.1, -0.5, 0.8]
    fitp = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        fit_gaussian_gllvm(Yp; K = 1, has_phy_unique = true, Σ_phy = S)
    end
    if fitp.converged
        @test convergence_status(fitp; y = Yp, Σ_phy = S) in (:converged, :degenerate)
    end
    @test_throws r"phylogenetic block.*Pass `Σ_phy` too" convergence_status(fitp; y = Yp)

    # y of the wrong size is an error, not "converged"
    fit0 = fit_gaussian_gllvm(E; K = 1)
    @test convergence_status(fit0; y = E) === :converged
    @test_throws r"`y` has size \(6, 70\)" convergence_status(fit0; y = E[:, 1:70])
    @test_throws r"`y` has size \(80, 6\)" convergence_status(fit0; y = permutedims(E))
end
