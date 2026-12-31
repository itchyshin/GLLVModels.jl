# A known sampling covariance between rows in the general Gaussian REML model (internal), against
# dense formulas that share no code with src/.
using Test, GLLVModels, LinearAlgebra, SparseArrays
using ForwardDiff, StableRNGs

isdefined(@__MODULE__, :REMLGeneralDense) ||
    include(joinpath(@__DIR__, "..", "gaussian_reml_dense.jl"))

_rk_rel(a, b) = norm(a - b) / max(1.0, norm(b))

# Studies of 1 to `most` rows in random order; within a study the errors are correlated.
function _rk_block_V(rng, N, most)
    V = zeros(N, N)
    order = sortperm(rand(rng, N))
    i = 1
    while i <= N
        idx = order[i:min(N, i + rand(rng, 1:most) - 1)]
        A = randn(rng, length(idx), length(idx) + 2)
        V[idx, idx] = 0.3 .* (A * A') ./ size(A, 2) + 0.05I
        i += length(idx)
    end
    return Matrix(Symmetric(V))
end
_rk_with_V(rng, D, most) = merge(D, (; known = _rk_block_V(rng, length(D.y), most)))

@testset "known sampling covariance" begin
    @testset "Diagonal(d) + F Fᵀ is V" begin
        for seed in 1:20
            rng = StableRNG(seed)
            V = _rk_block_V(rng, 30, 6)
            d, F = _RGP._reml_known(V, 30)
            @test Matrix(Diagonal(d)) + Matrix(F * F') ≈ V rtol = 1e-12
            @test all(>(0), d)
        end
        # Independent rows need no columns; a singular block keeps d at zero.
        d, F = _RGP._reml_known(Matrix(Diagonal([1.0, 2.0, 0.0])), 3)
        @test d == [1, 2, 0] && size(F) == (3, 0)
        d, F = _RGP._reml_known(ones(3, 3), 3)
        @test maximum(abs, d) <= 1e-12 && Matrix(F * F') ≈ ones(3, 3)
    end

    @testset "value, score, AI, T and Hessian match dense on 120 random designs" begin
        bad = Any[]
        for seed in 1:120
            D, θ, _ = _RGD.random_design(seed)
            D = _rk_with_V(StableRNG(seed), D, 2 + seed % 6)
            M = _rg_model(D)
            pt = _RGP._reml_point(θ, M)
            so = _RGD.second_order(θ, D)
            e = (abs(pt.f - _RGD.value(θ, D)) / max(1, abs(pt.f)),
                _rk_rel(pt.g, so.score),
                _rk_rel(_RGP._reml_average_information(pt.st, M), so.AI),
                _rk_rel(_RGP._reml_T(pt.g, pt.dS, M), so.T))
            maximum(e) <= 1e-9 || push!(bad, (seed, e))
            h = _rk_rel(_RGP._reml_observed(pt, M), so.hessian)
            h <= 1e-5 || push!(bad, (seed, :hessian, h))
        end
        @test bad == Any[]
    end

    @testset "sparse path" begin
        for (label, D, θ) in _RGD.sparse_cases()
            @testset "$label" begin
                D = _rk_with_V(StableRNG(5), D, 4)
                M = _rg_model(D)
                @test !M.dense
                pt = _RGP._reml_point(θ, M)
                so = _RGD.second_order(θ, D)
                @test pt.f ≈ _RGD.value(θ, D) rtol = 1e-10
                @test _rk_rel(pt.g, so.score) <= 1e-9
                @test _rk_rel(_RGP._reml_average_information(pt.st, M), so.AI) <= 1e-9
            end
        end
    end

    @testset "no residual variance: a random-effects meta-analysis" begin
        for seed in 1:20
            rng = StableRNG(seed)
            N = 40
            V = _rk_block_V(rng, N, 5)
            study = repeat(1:20, inner = 2)
            y = 0.6 .* randn(rng, 20)[study] .+ cholesky(Symmetric(V)).L * randn(rng, N)
            D = _RGD.design(y, ones(N, 1), [_RGD.term("study", study, ones(1, N))];
                resid = zeros(Int, N), known = V)
            M = _rg_model(D)
            a = _RGP._reml_ai(M)
            grid = minimum(_RGD.value([t], D) for t in 0:0.002:2)
            @test a.converged
            @test a.value ≈ _RGD.value(a.theta, D) atol = 1e-8
            @test a.value <= grid + 1e-8 && a.value >= grid - 1e-3
        end
    end

    @testset "search: AI-REML and L-BFGS agree, units do not matter" begin
        n = 0
        bad = Any[]
        for seed in 1:60
            D, _, _ = _RGD.random_design(seed)
            rng = StableRNG(seed + 10^6)
            D = _rk_with_V(rng, D, 4)
            D = _RGD.redraw(D, _RGD.generic(rng, D), rng)
            M = _rg_model(D)
            isempty(_RGP._reml_lost(M)) || continue
            n += 1
            a = _RGP._reml_ai(M; spread = 10)
            b = _RGP._reml_ai(M; spread = 10, algorithm = :lbfgs)
            a.converged || push!(bad, (seed, a.status))
            a.value <= b.value + 1e-4 || push!(bad, (seed, :worse, a.value - b.value))
            abs(a.value - _RGD.value(a.theta, D)) <= 1e-7 || push!(bad, (seed, :value))
            c = 1e4
            u = _RGP._reml_ai(_rg_model(merge(D, (; y = c .* D.y, known = c^2 .* D.known))); spread = 10)
            shift = (length(D.y) - size(D.X, 2)) * log(c)
            abs(u.value - shift - a.value) <= 1e-5 || push!(bad, (seed, :units, u.value - shift - a.value))
        end
        @test n >= 30
        @test bad == Any[]
    end

    @testset "refusals" begin
        N = 6
        t = [_RGP._REMLTerm("a", [1, 1, 2, 2, 3, 3], ones(1, N))]
        model(V; resid = ones(Int, N)) = _RGP._REMLModel(collect(1.0:N), ones(N, 1), t; known = V, resid)
        @test_throws ArgumentError model(ones(N, N - 1))
        @test_throws ArgumentError model(ones(N - 1, N - 1))
        @test_throws ArgumentError model(Matrix(1.0I, N, N) .+ [i < j for i in 1:N, j in 1:N])
        @test_throws ArgumentError model(Matrix(1.0I, N, N) .- 0.9 .* [i != j for i in 1:N, j in 1:N])
        @test_throws ArgumentError model(Matrix(Diagonal([1, 1, 1, 1, 1, -1.0])))
        @test_throws ArgumentError model(fill(NaN, N, N))
        @test_throws ArgumentError model(zeros(N, N); resid = zeros(Int, N))
        @test isfinite(_RGP._reml_value([1.0, 0.0], model(ones(N, N))))
    end
end
