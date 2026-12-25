# refs #1568 (D-388, items 2 and 12): a trait with the same value in every observed cell gives a
# warning, once per session. The fit and its `converged` flag are not changed.
using GLLVModels, Test, Random, Distributions, LinearAlgebra, Statistics

const _CT_RESET = GLLVModels._reset_unidentified_warnings!
_ct_logs(f) = (_CT_RESET(); first(Test.collect_test_logs(f; min_level = Base.CoreLogging.Warn)))
_ct_has(logs, what) = any(l -> occursin(what, string(l.message)), logs)
const _CT = "same value in every observed cell"

function _ct_data(; n = 60)
    rng = MersenneTwister(1568)
    Λ = reshape([0.8, -0.6, 0.5, 0.7, -0.4], 5, 1)
    return Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, 5, n)
end

@testset "constant trait: warning, finite estimates, unchanged fit" begin
    n = 60
    for c in (0.0, 2.0)
        Y = _ct_data(; n)
        Y[3, :] .= c
        for call in (() -> fit_gaussian_gllvm(Y; K = 1),
                     () -> fit_gllvm(Y; family = Normal(), K = 1),
                     () -> fit_gaussian_gllvm(Y; K = 1, X = GLLVModels._trait_intercept_design(5, n)))
            logs = _ct_logs(call)
            @test _ct_has(logs, _CT)
            @test _ct_has(logs, "row(s) 3 of Y")
            # Once per session.
            again = first(Test.collect_test_logs(call; min_level = Base.CoreLogging.Warn))
            @test !_ct_has(again, _CT)
            fit = call()
            @test fit.converged
            @test isfinite(fit.logLik)
            @test all(isfinite, fit.pars.Λ) && isfinite(fit.pars.σ_eps) && fit.pars.σ_eps > 0
        end
        # The fit is the maximum of its own likelihood: the same model on data where the row
        # varies by a tiny amount gives nearly the same value, so it is not an artefact.
        f = fit_gllvm(Y; family = Normal(), K = 1)
        Yj = copy(Y)
        Yj[3, :] .+= 1e-5 .* randn(MersenneTwister(2), n)
        @test f.logLik ≈ fit_gllvm(Yj; family = Normal(), K = 1).logLik atol = 1e-3
        @test abs(f.pars.Λ[3, 1]) < 1e-6
    end
end

@testset "constant trait: masked cells and offsets" begin
    Y = _ct_data()
    M = trues(size(Y))
    M[3, 1:4] .= false
    Yc = copy(Y)
    Yc[3, 5:end] .= 1.5                       # constant only where it is observed
    @test _ct_has(_ct_logs(() -> fit_gaussian_gllvm(Yc; K = 1, mask = M, iterations = 30)), _CT)
    @test !_ct_has(_ct_logs(() -> fit_gaussian_gllvm(Yc; K = 1, iterations = 30)), _CT)
    # Equal responses with an offset that varies are not constant once it is taken off.
    Yo = copy(Y)
    Yo[3, :] .= 1.5
    O = zeros(size(Y))
    O[3, :] .= randn(MersenneTwister(3), size(Y, 2))
    @test !_ct_has(_ct_logs(() -> fit_gaussian_gllvm(Yo; K = 1, offset = O, iterations = 30)), _CT)
end

@testset "ordinary data stays silent" begin
    Y = _ct_data()
    @test isempty(_ct_logs(() -> fit_gaussian_gllvm(Y; K = 1)))
    @test isempty(_ct_logs(() -> fit_gllvm(Y; family = Normal(), K = 1)))
    @test isempty(_ct_logs(() -> fit_gaussian_pervar_gllvm(Y; K = 1)))
end

@testset "per-trait variances: the log-likelihood has no upper limit" begin
    Y = _ct_data()
    Y[3, :] .= 0
    logs = _ct_logs(() -> fit_gaussian_pervar_gllvm(Y; K = 1))
    @test _ct_has(logs, _CT)
    @test _ct_has(logs, "no upper limit")
    # A fixed residual SD bounds it, so that sentence is left out.
    logs = _ct_logs(() -> fit_gaussian_pervar_gllvm(Y; K = 1, fixed_residual_sd = 0.1))
    @test _ct_has(logs, _CT)
    @test !_ct_has(logs, "no upper limit")
end

@testset "zero-mean warning looks at observed cells and takes the offset off (refs #1444)" begin
    rng = MersenneTwister(1444)
    zm = "zero-mean Gaussian GLLVM"
    Y = randn(rng, 4, 60)
    M = trues(size(Y))
    M[2, 1:40] .= false
    @test !_ct_has(_ct_logs(() -> fit_gaussian_gllvm(Y; K = 1, mask = M, iterations = 30)), zm)
    # Mean 2.5 SD on the observed cells. Filling the hidden cells with the mean would call it more than 3.
    Yb = copy(Y)
    r = Y[2, 41:60]
    Yb[2, 41:60] .= (r .- mean(r)) ./ std(r) .+ 2.5
    @test !_ct_has(_ct_logs(() -> fit_gaussian_gllvm(Yb; K = 1, mask = M, iterations = 30)), zm)
    # A large mean that the offset accounts for is not a problem; one that it does not is.
    O = fill(10.0, size(Y))
    @test !_ct_has(_ct_logs(() -> fit_gaussian_gllvm(Y .+ O; K = 1, offset = O, iterations = 30)), zm)
    @test _ct_has(_ct_logs(() -> fit_gaussian_gllvm(Y; K = 1, offset = O, iterations = 30)), zm)
end
_CT_RESET()
