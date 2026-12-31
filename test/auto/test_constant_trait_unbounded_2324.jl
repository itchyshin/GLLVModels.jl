# refs #2324: with per-trait variances, a constant trait that the model can fit leaves the
# log-likelihood without an upper limit. The numbers are kept and `converged` is false.
using GLLVModels, Test, Random, LinearAlgebra
using Logging: NullLogger, with_logger

function _ub_seed(seed; n = 60)
    rng = MersenneTwister(seed)
    Λ = reshape([0.8, -0.6, 0.5, 0.7, -0.4], 5, 1)
    return Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, 5, n)
end
_ub_data(; n = 60) = _ub_seed(2324; n)
_ub(c; n = 60) = (Y = _ub_data(; n); Y[3, :] .= c; Y)
_quiet(f) = with_logger(f, NullLogger())

# Most has_diag fits of such data run towards σ_eps = 0 and fail the stop already. These data stop at
# an interior local point instead (one intercept shared by all traits) and were reported converged.
@testset "has_diag: converged = false when the constant can be fitted" begin
    Y = _ub(2.0)
    Y[1, :], Y[2, :], Y[4, :], Y[5, :] = eachrow(_ub_seed(1)[[1, 2, 4, 5], :])
    one = ones(5, 60, 1)
    fit = _quiet(() -> fit_gaussian_gllvm(Y; K = 1, has_diag = true, X = one))
    raw = _quiet(() -> fit_gaussian_gllvm(Y; K = 1, has_diag = true, X = one,
                                          _flag_limits = false))     # the bootstrap's refit
    @test raw.converged
    @test !fit.converged
    @test convergence_status(fit) === :boundary
    @test boundary_params(fit) == [(name = "trait 3", kind = :constant_trait)]
    @test raw.logLik == fit.logLik
    @test raw.pars.θ_packed == fit.pars.θ_packed
    # A request for quadrature keeps the exact fit and its verdict.
    @test !_quiet(() -> fit_gaussian_gllvm(Y; K = 1, has_diag = true, X = one,
                                           aghq = 3)).converged
    # Value 0 and a per-trait intercept: not converged as well.
    for (c, design) in ((0.0, nothing), (2.0, GLLVModels._trait_intercept_design(5, 60)))
        @test !_quiet(() -> fit_gaussian_gllvm(_ub(c); K = 1, has_diag = true,
                                               X = design)).converged
    end
end

@testset "has_diag: verdict unchanged when the constant cannot be fitted" begin
    Y = _ub_seed(2)
    Y[3, :] .= 2.0
    fit = _quiet(() -> fit_gaussian_gllvm(Y; K = 1, has_diag = true))     # no intercept
    @test fit.converged
    # Without per-trait variances the residual SD is shared: no change.
    @test _quiet(() -> fit_gaussian_gllvm(_ub(0.0); K = 1)).converged
end

@testset "which constants a design can fit" begin
    f(Y, X, any = false) = GLLVModels._unbounded_constant_traits(Y, nothing, X,
        X === nothing ? Int[] : axes(X, 3), any)
    X = GLLVModels._trait_intercept_design(5, 60)
    slope = reshape(repeat(range(-1, 1; length = 60)', 5), 5, 60, 1)
    @test f(_ub(0.0), nothing) == [3]
    @test f(_ub(2.0), nothing) == Int[]
    @test f(_ub(2.0), nothing, true) == [3]
    @test f(_ub(2.0), X) == [3]
    @test f(_ub(2.0), 1e8 .* X) == [3]
    @test f(_ub(2.0), slope) == Int[]
end

@testset "per-trait variances: every unweighted route" begin
    n = 60
    M = trues(5, n)
    M[3, 1:4] .= false
    Yc = _ub(2.0)
    Yc[3, 1:4] .= 7.0                                        # constant only where observed
    one = ones(5, n, 1)
    # A tiny iteration budget for the polish keeps ψ² away from zero: the verdict does not
    # depend on where the search stopped.
    for call in (() -> fit_gaussian_pervar_gllvm(_ub(0.0); K = 1),
                 () -> fit_gaussian_pervar_gllvm(_ub(2.0); K = 1),
                 () -> fit_gaussian_pervar_gllvm(_ub(2.0); K = 1, method = :lbfgs),
                 () -> fit_gaussian_pervar_gllvm(_ub(2.0); K = 1, method = :lbfgs, g_tol = 1e3),
                 () -> fit_gaussian_pervar_gllvm(_ub(2.0); K = 1, X = one),
                 () -> fit_gaussian_pervar_gllvm(_ub(0.0); K = 1, X = zeros(5, n, 0)),
                 () -> fit_gaussian_pervar_gllvm(Yc; K = 1, mask = M),
                 () -> fit_gaussian_pervar_gllvm(Yc; K = 1, mask = M, g_tol = 1e3),
                 () -> fit_gllvm(_ub(2.0); family = GLLVModels.Normal(), K = 1, pervar = true))
        fit = _quiet(call)
        @test !fit.converged
        @test isfinite(fit.loglik)
    end
end

@testset "per-trait variances: unchanged where there is an upper limit" begin
    # Nonzero value and no intercept.
    @test _quiet(() -> fit_gaussian_pervar_gllvm(_ub(2.0); K = 1,
                                                 X = zeros(5, 60, 0))).converged
    # A fixed residual SD bounds the likelihood (weights need one).
    W = fill(2.0, 5, 60)
    for kw in ((;), (; weights = W))
        fit = _quiet(() -> fit_gaussian_pervar_gllvm(_ub(0.0); K = 1,
                                                     fixed_residual_sd = 0.5, kw...))
        traits = GLLVModels._pervar_zero_variance_traits(fit)
        @test fit.converged == isempty(traits)
    end
    @test _quiet(() -> fit_gaussian_pervar_gllvm(_ub_data(); K = 1)).converged
end
