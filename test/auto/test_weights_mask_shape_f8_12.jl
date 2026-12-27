# `_normalize_weights` reads `mask[t, s]` inside an `@inbounds` loop, and `fit_gllvm`
# calls it before any fitter has checked the mask's shape. With `weights` set, a mask
# of the wrong shape was therefore indexed out of bounds: a raw BoundsError under
# `--check-bounds=yes`, an unchecked read of whatever memory follows the mask
# otherwise. Without `weights` the same mask already gave a DimensionMismatch.
using Test
using GLLVModels
using Distributions: Poisson
using Random

@testset "weights with a wrong-shape mask is a DimensionMismatch" begin
    rng = Xoshiro(5)
    p, n = 4, 25
    Y = rand(rng, Poisson(3), p, n)
    nw = GLLVModels._normalize_weights
    for bad in (trues(n, p), trues(p - 1, n), trues(p, n - 1), trues(p + 1, n), trues(p, n + 2))
        @test_throws DimensionMismatch nw(ones(n), p, n; Y = Y, mask = bad)
        @test_throws DimensionMismatch nw(2.0, p, n; mask = bad)
        @test_throws DimensionMismatch fit_gllvm(Y; family = Poisson(), K = 1, weights = ones(n), mask = bad)
        # the same mask without weights: the class of error the fitter already raised
        @test_throws DimensionMismatch fit_gllvm(Y; family = Poisson(), K = 1, mask = bad)
    end
    msg = try
        fit_gllvm(Y; family = Poisson(), K = 1, weights = ones(n), mask = trues(n, p)); ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("mask is (25, 4)", msg) && occursin("Y is (4, 25)", msg)

    # A mask of the right shape is unchanged: masked cells get weight 0, others keep theirs.
    mask = trues(p, n); mask[2, 3] = false
    W = nw(fill(2.0, n), p, n; Y = Y, mask = mask)
    @test W[2, 3] == 0.0 && sum(W) == 2.0 * (p * n - 1)
    @test nw(nothing, p, n; mask = trues(n, p)) === nothing      # no weights: nothing to check
end
