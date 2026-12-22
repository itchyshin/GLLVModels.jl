using Test, Random, Distributions, GLLVModels
using GLLVModels: StatsAPI

@testset "nobs/bic refuse a wrong-size mask (#1629)" begin
    Random.seed!(1129)
    p, n = 6, 40
    Y = rand(Poisson(2), p, n)
    fit = fit_poisson_gllvm(Y; K = 1, iterations = 30)
    bad = trues(p, n + 1)
    @test_throws DimensionMismatch StatsAPI.nobs(fit, Y; mask = bad)
    @test_throws DimensionMismatch StatsAPI.bic(fit, Y; mask = bad)
    @test_throws DimensionMismatch StatsAPI.nobs(fit, Y; mask = trues(p - 1, n))
    good = trues(p, n); good[1, 1] = false
    @test StatsAPI.nobs(fit, Y; mask = good) == p * n - 1
end

@testset "nobs/bic wrong-size mask: further cases and unchanged right-size value (#1629)" begin
    Random.seed!(1129)
    p, n = 6, 40
    Y = rand(Poisson(2), p, n)
    fit = fit_poisson_gllvm(Y; K = 1, iterations = 30)
    # a Missing-eltype Y takes the same check (the mask branch comes first)
    Ym = Matrix{Union{Missing,Int}}(Y); Ym[2, 3] = missing
    @test_throws DimensionMismatch StatsAPI.nobs(fit, Ym; mask = trues(p, n + 1))
    # a transposed mask is also the wrong size
    @test_throws DimensionMismatch StatsAPI.nobs(fit, Y; mask = trues(n, p))
    # a right-size mask: same count and same BIC as the explicit-n form
    good = trues(p, n); good[1, 1] = false; good[4, 7] = false
    @test StatsAPI.nobs(fit, Y; mask = good) == p * n - 2
    @test StatsAPI.bic(fit, Y; mask = good) == StatsAPI.bic(fit, p * n - 2)
    @test StatsAPI.nobs(fit, Y; mask = trues(p, n)) == p * n
    @test StatsAPI.nobs(fit, Y) == p * n
end

@testset "nobs vector-y wrong-length mask (#1629)" begin
    nw = "((((t1:0.6,t2:0.6):0.3,t3:0.9):0.4,(t4:0.5,t5:0.5):0.8):0.3,((t6:0.6,t7:0.6):0.5,t8:1.1):0.5);"
    y = [0.3, -0.4, 1.1, 0.2, -0.9, 0.5, 0.8, -0.1]
    fit = fit_phylo_gaussian(augmented_phy(nw), y)
    @test_throws DimensionMismatch StatsAPI.nobs(fit, y; mask = trues(length(y) + 1))
    @test_throws DimensionMismatch StatsAPI.nobs(fit, y; mask = trues(length(y) - 1, 1))
    @test StatsAPI.nobs(fit, y; mask = [trues(length(y) - 1); false]) == length(y) - 1
    # same length, wrong shape: only a vector or an n-by-1 matrix is a mask for a response vector
    @test_throws DimensionMismatch StatsAPI.nobs(fit, y; mask = trues(1, length(y)))
    @test_throws DimensionMismatch StatsAPI.nobs(fit, y; mask = trues(2, 4))
    @test StatsAPI.nobs(fit, y; mask = trues(length(y), 1)) == length(y)
end

# MixedFamilyFit has its own `nobs` method (src/families/mixed.jl), shared with OrderedBetaFit
# and QuadraticFit, so both methods are checked.
@testset "nobs/bic matrix Y: vec(mask) is counted, a wrong number of cells is refused (#1629)" begin
    Random.seed!(1129)
    p, n = 6, 40
    Y = rand(Poisson(2), p, n)
    good = trues(p, n); good[1, 1] = false; good[4, 7] = false
    for fit in (fit_poisson_gllvm(Y; K = 1, iterations = 30),
                fit_mixed_gllvm(Y; families = [Poisson() for _ in 1:p], K = 1))
        @testset "$(nameof(typeof(fit)))" begin
            @test StatsAPI.nobs(fit, Y; mask = good) == p * n - 2
            @test StatsAPI.nobs(fit, Y; mask = vec(good)) == p * n - 2
            @test StatsAPI.bic(fit, Y; mask = vec(good)) == StatsAPI.bic(fit, Y; mask = good)
            for bad in (trues(p * n + 1), trues(p * n - 1), trues(p, n + 1), trues(n, p))
                @test_throws DimensionMismatch StatsAPI.nobs(fit, Y; mask = bad)
                @test_throws DimensionMismatch StatsAPI.bic(fit, Y; mask = bad)
            end
        end
    end
end
