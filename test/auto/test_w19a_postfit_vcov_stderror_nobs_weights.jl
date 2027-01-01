module TestW19APostfitVcovStderrorNobsWeights

using Test, Random, Distributions, GLLVModels
using GLLVModels: StatsAPI
using LinearAlgebra: diag

@testset "Wald response guidance and weighted observation counts" begin
    rng = Random.Xoshiro(1584)
    p, n = 4, 80
    z = randn(rng, n)
    Y = [rand(rng, Poisson(exp(0.5 + t * x / 5))) for t in 1:p, x in z]
    N = fill(5, p, n)
    B = rand(rng, Binomial(5, 0.4), p, n)
    X = randn(rng, p, n, 1)
    pois = fit_poisson_gllvm(Y; K = 1)
    bin = fit_binomial_gllvm(B; K = 1, N)
    covfit = fit_gllvm_cov(Y; family = Poisson(), K = 1, X)

    for f in (StatsAPI.vcov, StatsAPI.stderror)
        for fit in (pois, bin, covfit)
            call = "$f(fit, Y)"
            err = try
                f(fit)
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin(call, sprint(showerror, err))
            fit === covfit && @test occursin("X = X", sprint(showerror, err))
        end
        for T in (GLLVModels.GllvmFit, GLLVModels.JointPhyloGroupedGaussianFit,
                  GLLVModels.GroupedGaussianFit, GLLVModels.GroupedNonGaussianFit,
                  GLLVModels.PrecisionMultivariateFit, GLLVModels.UnitLatentUniqueGaussianFit)
            @test which(f, (T,)) !== which(f, (typeof(pois),))
        end
    end
    quad = GLLVModels.QuadraticFit(Poisson(), pois.β, pois.Λ, zero(pois.Λ),
                                   NaN, pois.link, pois.loglik, false, 0)
    @test_throws ArgumentError StatsAPI.vcov(quad)
    @test_throws "vcov(fit, Y)" StatsAPI.stderror(quad)

    for (fit, data, kw) in ((pois, Y, (;)), (bin, B, (; N)))
        V = StatsAPI.vcov(fit, data; kw...)
        se = StatsAPI.stderror(fit, data; kw...)
        @test !isempty(se)
        @test isequal(diag(V), se .^ 2)
    end
    @test !isempty(StatsAPI.vcov(covfit, Y; X))
    @test length(StatsAPI.stderror(covfit, Y; X)) == length(covfit.γ)

    w = fill(0.5, size(Y))
    w[:, 1] .= 0
    w[1, 2] = 3
    fit = fit_gllvm(Y; family = Poisson(), K = 1, weights = w)
    mask = trues(size(Y))
    mask[1, 1:2] .= false
    Ym = Matrix{Union{Missing, Int}}(Y)
    Ym[2, 2] = missing
    used = length(Y) - p
    @test StatsAPI.nobs(fit, Y) == length(Y)
    @test StatsAPI.nobs(fit, Y; mask, weights = nothing) == count(mask)
    @test_throws ArgumentError StatsAPI.bic(fit, Y)
    @test_throws ArgumentError StatsAPI.bic(fit, used)
    @test StatsAPI.bic(pois, Y) == StatsAPI.bic(pois, length(Y))
    @test StatsAPI.nobs(fit, Y; weights = zero(w)) == 0
    @test_throws ArgumentError StatsAPI.bic(fit, Y; weights = zero(w))
    score(k) = StatsAPI.dof(fit) * log(k) - 2 * fit.loglik
    @test StatsAPI.nobs(fit, Y; weights = w) == used
    @test StatsAPI.bic(fit, Y; weights = w) == score(used)
    @test StatsAPI.nobs(fit, Y; mask, weights = w) == used - 1
    # a training mask kept on the fit applies to the weighted count as well
    mfit = fit_gllvm(Y; family = Poisson(), K = 1, weights = w, mask)
    @test StatsAPI.nobs(mfit, Y; weights = w) == used - 1
    # weights of 0 and 1: the ordinary `bic(fit, Y)` rule is unchanged by the keyword
    w01 = Float64.(w .> 0)
    fit01 = fit_gllvm(Y; family = Poisson(), K = 1, weights = w01)
    @test StatsAPI.bic(fit01, Y; weights = w01) == StatsAPI.bic(fit01, Y)
    @test StatsAPI.nobs(fit, Ym; mask = vec(mask), weights = w) == used - 2
    @test StatsAPI.bic(fit, Ym; mask, weights = w) == score(used - 2)
    for f in (StatsAPI.nobs, StatsAPI.bic)
        @test_throws DimensionMismatch f(fit, Y; weights = transpose(w))
        @test_throws DimensionMismatch f(fit, Y; mask = mask', weights = w)
        for bad in (-1.0, NaN, Inf)
            invalid = copy(w)
            invalid[1, 1] = bad
            @test_throws ArgumentError f(fit, Y; mask, weights = invalid)
        end
    end
end

end
