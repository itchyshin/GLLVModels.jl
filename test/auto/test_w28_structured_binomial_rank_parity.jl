module W28BinomRankParityTests

using Test
import Random
import GLLVModels as G

@testset "Structured binomial rank fit summaries" begin
    for (link, name, ok) in ((G.ProbitLink(), "probit", true), (G.CLogLogLink(), "cloglog", false))
        y = Union{Missing,Float64}[1 missing 0 1]
        n = Union{Missing,Float64}[2 missing 2 2]
        fit = G.BinomialRankSourcesFit([0.25], [ones(1, 1)], [0.25, 0.0],
            -3.5, 3, ok, ok ? 0.0 : 1.0, 1, NamedTuple[], link, y, n)
        @test G.StatsAPI.coef(fit) == [0.25]
        @test G.StatsAPI.nobs(fit) == 3
        @test G.StatsAPI.dof(fit) == 2
        @test G.StatsAPI.loglikelihood(fit) == -3.5
        @test G.isconverged(fit) === ok
        @test sprint(show, fit) ==
            "BinomialRankSourcesFit(link=$name, nobs=3, dof=2, loglik=-3.5, converged=$ok)"
    end
end

@testset "Observed success and trial pairs" begin
    mask = G._binomial_rank_mask
    y = Union{Missing,Int}[1 missing 0; 0 1 1]
    n = Union{Missing,Int}[2 3 missing; missing 2 3]
    paired = Bool[1 0 0; 0 1 1]
    @test mask(y, n, nothing) == paired
    @test mask(y, n, paired) == paired
    @test mask(y, nothing, nothing) == .!ismissing.(y)
    @test mask([0 1], nothing, nothing) === nothing
    @test_throws ArgumentError mask([0, 1], nothing, nothing)
    @test_throws ArgumentError mask(zeros(1, 0), nothing, nothing)
    @test_throws ArgumentError mask(y, ones(3, 2), nothing)
    @test_throws ArgumentError mask(y, n, Int.(paired))
    @test_throws r"missing trial count" mask(y, n, .!ismissing.(y))
    # Each matrix has a measurement in row one, but never at the same unit.
    n[1, 1] = missing
    @test_throws r"trait 1 .*no observed cell" mask(y, n, nothing)
    @test_throws ArgumentError mask(y, n, .!ismissing.(y) .& .!ismissing.(n))
end

@testset "Complete binomial folds validate before fitting" begin
    rng = Random.Xoshiro(2801)
    Y = [0 1 1 0; 1 0 1 0]
    D = hcat(ones(length(Y)), randn(rng, length(Y)))
    src = G.SourceCovariance([1.0 0.3; 0.3 1.0]; groups=[1, 1, 2, 2], mode=:indep)
    inputs(; y=Y, n=nothing, design=D, train=[1, 2], sources=[src], link=:probit) =
        G._binomial_rank_cv_inputs(y, n, design, train, sources, link)
    @test inputs().N == ones(Int, size(Y))
    for (option, T) in ((:probit, G.ProbitLink), ("PROBIT", G.ProbitLink),
                        ("cloglog", G.CLogLogLink), (:cloglog, G.CLogLogLink),
                        (G.ProbitLink(), G.ProbitLink), (G.CLogLogLink(), G.CLogLogLink))
        @test inputs(link=option).link isa T
    end
    for bad in (:logit, "unknown", nothing, missing)
        @test_throws ArgumentError inputs(link=bad)
    end
    @test inputs(train=Bool[1, 0, 1, 0]).training == [1, 3]
    @test inputs(train=2:3).training == 2:3
    for bad in (Int[], [1], 1:4, [0, 1], [1, 5], [2, 2], [1.0, 2.0],
                Bool[1, 0], trues(4), Any[true, 2])
        @test_throws ArgumentError inputs(train=bad)
    end
    @test_throws ArgumentError inputs(design=D[1:4, :])
    @test_throws ArgumentError inputs(design=fill(Inf, size(D)))
    @test_throws ArgumentError inputs(sources=G.SourceCovariance[])
    @test_throws ArgumentError inputs(sources=[G.SourceCovariance(ones(1, 1); groups=[1, 1])])
    missing_y = Matrix{Union{Int,Missing}}(Y)
    missing_y[2, 4] = missing
    @test_throws r"masked binomial CV" inputs(y=missing_y)
    @test_throws r"masked binomial CV" inputs(n=missing_y)
    @test_throws ArgumentError inputs(y=2 .* Y)
    @test_throws ArgumentError inputs(y=Y ./ 2)
    @test_throws ArgumentError inputs(n=1 .+ Y)
    for count in (0, -1, 1.5, NaN, Inf, 2^53 + 1)
        @test_throws ArgumentError inputs(n=fill(count, size(Y)))
    end
    limit = fill(2^53, size(Y))
    @test inputs(n=limit, y=Y .* limit).N === limit
    N = [2 3 4 5; 6 7 8 9]

    # Stop at the callback so this checks column order without compiling an optimizer.
    function inspect_fold(y, n, sources, design)
        @test y == Y[:, [4, 3]]
        @test n == N[:, [4, 3]]
        @test only(sources).projection == src.projection[[4, 3], :]
        @test design == D[[7, 8, 5, 6], :]
        error("fold inspected")
    end
    @test_throws r"fold inspected" G._structured_binomial_cv_score(
        Y, N, D, [4, 3], [src], "probit", inspect_fold)
end

end
