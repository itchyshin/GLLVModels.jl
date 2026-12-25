# Issue #1538: weighted PoissonFit `nobs(fit, Y; weights = ...)` and `bic(fit, Y; weights = ...)`
# support, matching Poisson observation-weight validation and mask/missing rules.
using Test
using GLLVModels
using GLLVModels: StatsAPI, nobs, bic, dof, loglikelihood
using Distributions: Poisson
using Random

@testset "weighted PoissonFit nobs/bic with weights keyword (#1538)" begin
    rng = Xoshiro(1538)
    p, n, K = 4, 24, 1
    lam = [0.6, -0.4, 0.5, 0.3]
    mu = [0.8, 0.4, 0.6, 1.0]
    z = randn(rng, n)
    Y = [rand(rng, Poisson(exp(mu[t] + lam[t] * z[s]))) for t in 1:p, s in 1:n]
    pn = p * n

    W0 = ones(p, n)
    W0[1, 3] = 0.0
    W0[4, 20] = 0.0
    M = trues(p, n)
    M[1, 3] = false
    M[4, 20] = false
    Wc = 0.5 .+ rand(Xoshiro(1539), p, n)

    f_unw = fit_poisson_gllvm(Y; K = K)
    f_w = fit_poisson_gllvm(Y; K = K, weights = W0)
    f_wc = fit_poisson_gllvm(Y; K = K, weights = Wc)

    @testset "nobs counts observed cells with positive weight" begin
        for f in (f_unw, f_w, f_wc)
            @test nobs(f, Y) == pn
            @test nobs(f, Y; weights = nothing) == pn
            @test nobs(f, Y; mask = M) == pn - 2
            @test nobs(f, Y; weights = 1.0) == pn
            @test nobs(f, Y; weights = 2.5) == pn
            @test nobs(f, Y; weights = 0.0) == 0
            @test nobs(f, Y; weights = Wc) == pn
            @test nobs(f, Y; weights = W0) == pn - 2
            @test nobs(f, Y; weights = W0) isa Integer

            # unit vector, 1×n row matrix, p×1 column matrix
            u = ones(n)
            u[2] = 0.0
            u[7] = 0.0
            @test nobs(f, Y; weights = u) == p * (n - 2)
            @test nobs(f, Y; weights = reshape(u, 1, n)) == p * (n - 2)
            @test nobs(f, Y; weights = reshape([1.0, 0.0, 2.0, 0.5], p, 1)) == (p - 1) * n
        end
        @test StatsAPI.nobs(f_w, Y; weights = W0) == StatsAPI.nobs(f_w, Y; mask = M)
    end

    @testset "nobs respects mask and missing cells" begin
        # positive weight at a masked cell is excluded
        M2 = trues(p, n)
        M2[2, 5] = false
        @test nobs(f_w, Y; mask = M2, weights = W0) == pn - 3
        @test nobs(f_unw, Y; mask = M2, weights = ones(p, n)) == pn - 1

        # non-finite / missing weight at a masked or missing cell is ignored
        Wnan = ones(p, n)
        Wnan[2, 5] = NaN
        Wnan[3, 8] = -2.0
        Mnan = trues(p, n)
        Mnan[2, 5] = false
        Mnan[3, 8] = false
        @test nobs(f_w, Y; mask = Mnan, weights = Wnan) == pn - 2

        Ym = Matrix{Union{Missing, Int}}(Y)
        Ym[2, 3] = missing
        Wmiss = Matrix{Union{Missing, Float64}}(ones(p, n))
        Wmiss[2, 3] = missing
        @test nobs(f_w, Ym; weights = Wmiss) == pn - 1
        @test nobs(f_w, Ym; weights = W0) == pn - 3
        @test nobs(f_unw, Ym) == pn - 1
    end

    @testset "bic accepts weights keyword" begin
        # unweighted fit: bic uses the validated positive-weight cell count
        @test bic(f_unw, Y; weights = nothing) ≈ bic(f_unw, Y)
        @test bic(f_unw, Y; weights = Wc) ≈ bic(f_unw, Y)
        @test bic(f_unw, Y; weights = W0) ≈ dof(f_unw) * log(pn - 2) - 2 * loglikelihood(f_unw)
        @test bic(f_unw, Y; weights = W0) ≈ bic(f_unw, Y; mask = M)
        M2 = trues(p, n)
        M2[2, 5] = false
        @test bic(f_unw, Y; mask = M2, weights = W0) ≈
              dof(f_unw) * log(nobs(f_unw, Y; mask = M2, weights = W0)) - 2 * loglikelihood(f_unw)

        # weighted fit: no MethodError; refuses undefined log-likelihood with ArgumentError
        for (kw) in ((weights = W0,), (mask = M, weights = W0), (weights = nothing,))
            err = try
                bic(f_w, Y; kw...)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("observation weights", sprint(showerror, err))
        end
    end

    @testset "invalid weights and mask shapes are rejected" begin
        Wneg = ones(p, n)
        Wneg[1, 2] = -0.1
        Wnan = ones(p, n)
        Wnan[1, 2] = NaN
        Winf = ones(p, n)
        Winf[1, 2] = Inf
        Wminf = ones(p, n)
        Wminf[1, 2] = -Inf
        Wmiss = Matrix{Union{Missing, Float64}}(ones(p, n))
        Wmiss[2, 3] = missing

        for f in (f_unw, f_w)
            for bad in (-1.0, NaN, Inf, -Inf, Wneg, Wnan, Winf, Wminf,
                        ones(p), ones(n, p), ones(p + 1, n), "1", Wmiss)
                @test_throws ArgumentError nobs(f, Y; weights = bad)
                @test_throws ArgumentError bic(f, Y; weights = bad)
            end
            @test_throws DimensionMismatch nobs(f, Y; weights = ones(n), mask = trues(n, p))
            @test_throws DimensionMismatch bic(f, Y; weights = ones(n), mask = trues(n, p))
        end
    end
end
