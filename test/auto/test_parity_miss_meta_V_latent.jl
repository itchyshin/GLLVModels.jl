using Test
using GLLVModels
using LinearAlgebra
using Random
using TOML

const _KVL_FIXTURE = joinpath(@__DIR__, "..", "fixtures", "parity_miss_meta_V", "known_v_latent_fixture.toml")

_kvl_close(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
_kvl_vec(x) = Float64[Float64(v) for v in x]

function _kvl_design(trait::Vector{Int}, T::Int)
    X = zeros(length(trait), T)
    for (i, t) in enumerate(trait)
        X[i, t] = 1.0
    end
    return X
end

# V is stored as its nonzero lower triangle (one-based i >= j).
function _kvl_V(case, n::Int)
    V = zeros(n, n)
    for (i, j, x) in zip(Int.(case["V_i"]), Int.(case["V_j"]), _kvl_vec(case["V_x"]))
        V[i, j] = x
        V[j, i] = x
    end
    return V
end

@testset "miss_meta_V latent + known V vs gllvmTMB" begin
    data = TOML.parsefile(_KVL_FIXTURE)
    @test data["comparator"] == "abs(a-b) <= 1e-6 + 1e-4*max(abs(a), abs(b))"
    @test data["ridge"] == GLLVModels._KNOWN_V_LAPLACE_RIDGE
    for case in data["case"]
        id = case["id"]
        n = Int(case["n"])
        T = Int(case["n_trait"])
        trait = Int.(case["trait"])
        unit = Int.(case["study"])
        y = _kvl_vec(case["y"])
        V = _kvl_V(case, n)
        X = _kvl_design(trait, T)
        case["covariate"] && (X = hcat(X, _kvl_vec(case["x"])))
        secs = @elapsed fit = GLLVModels._fit_gaussian_known_v_latent(y, X, trait, unit, V, meta_V(V);
            d = Int(case["d"]), unique = case["unique"])
        LLt_r = reshape(_kvl_vec(case["LLt"]), T, T)
        @info "miss_meta_V latent fixture" id secs julia_loglik = fit.loglik r_loglik = case["loglik"] max_LLt_abs = maximum(abs, fit.LLt - LLt_r) max_beta_abs = maximum(abs, fit.beta - _kvl_vec(case["beta"])) max_psi_abs = maximum(abs, fit.psi - _kvl_vec(case["psi"]))
        @testset "$(id)" begin
            @test fit.converged
            @test fit.sigma_estimated == case["sigma_estimated"]
            @test _kvl_close(fit.loglik, Float64(case["loglik"]))
            # Julia must not sit below the R optimum (a better Julia optimum is reported, not hidden).
            @test fit.loglik >= Float64(case["loglik"]) - 1e-6
            @test all(_kvl_close.(fit.beta, _kvl_vec(case["beta"])))
            @test all(_kvl_close.(fit.LLt, LLt_r))
            @test all(_kvl_close.(fit.psi, _kvl_vec(case["psi"])))
            @test _kvl_close(fit.sigma2, Float64(case["sigma2"]))
            if case["pdHess"]
                @test all(_kvl_close.(fit.se_beta, _kvl_vec(case["se_beta"])))
            end
        end
    end
end

# Smoke test only: the tolerances are loose and do not show that psi is recovered.
# About 600 rows; run with GLLVM_PARITY_TESTS=1.
@testset "miss_meta_V latent + known V recovery smoke" begin
    if get(ENV, "GLLVM_PARITY_TESTS", "0") != "1"
        @test_skip "set GLLVM_PARITY_TESTS=1 for the 150 x 4 recovery smoke"
    else
        rng = Xoshiro(20261221)
        U, T = 150, 4
        lam = [0.9, 0.6, -0.5, 0.4]
        psi = [0.10, 0.15, 0.08, 0.12]
        beta = [1.0, 0.0, -1.0, 0.5]
        trait = repeat(1:T, U)
        unit = repeat(1:U; inner = T)
        n = length(trait)
        v = 0.05 .+ 0.15 .* rand(rng, n)
        z = randn(rng, U)
        y = beta[trait] .+ lam[trait] .* z[unit] .+ sqrt.(psi[trait]) .* randn(rng, n) .+ sqrt.(v) .* randn(rng, n)
        X = _kvl_design(trait, T)
        Vd = Matrix(Diagonal(v))
        fit = GLLVModels._fit_gaussian_known_v_latent(y, X, trait, unit, Vd, meta_V(Vd))
        @test fit.converged
        @test !fit.sigma_estimated
        @test maximum(abs, fit.LLt - lam * lam') < 0.25
        @test maximum(abs, fit.beta - beta) < 0.25
        @test maximum(abs, fit.psi - psi) < 0.08
    end
end

@testset "miss_meta_V latent + known V refusals" begin
    y = [0.1, 0.2, 0.3, 0.4]
    X = _kvl_design([1, 2, 1, 2], 2)
    V = Matrix(0.1I, 4, 4)
    m = meta_V(V)
    f = GLLVModels._fit_gaussian_known_v_latent
    @test_throws ArgumentError f(y, X, [1, 2, 1], [1, 1, 2, 2], V, m)
    @test_throws ArgumentError f(y, X, [1, 2, 1, 2], [1, 1, 2, 2], V, m; d = 3)
    @test_throws ArgumentError f(y, X, [1, 3, 1, 3], [1, 1, 2, 2], V, m)
    @test_throws ArgumentError f(y, X, [1, 2, 1, 2], [1, 1, 2, 2], Matrix(0.1I, 3, 3), m)
end

@testset "miss_meta_V latent + known V non-PD Sigma in the SE step" begin
    # A non-positive-definite Sigma must give NaN (so NaN SEs and converged = false), not throw.
    spec = (n = 2, T = 1, d = 1, unique = false, sigma_estimated = false, sigma_fixed = 1e-3,
        trait = [1, 1], same = [true false; false true])
    Vbad = -Matrix(1.0I, 2, 2)
    nll = GLLVModels._kvl_joint_nll([0.0, 0.1], [0.1, 0.2], ones(2, 1), Vbad, spec)
    @test isnan(nll)
end
