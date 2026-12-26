# `gllvm(@formula(y ~ 1), Y, data; family = Normal(), K = 0, priors = ...)` takes the
# Gaussian intercept-only prior-table branch, which returned before the formula door's
# weights refusal. `weights` (even all-NaN) was accepted and silently dropped, while
# `fit_gllvm` refuses the same call ("prior tables currently require an ordinary
# ungrouped and unweighted route").
using Test
using GLLVModels
using Distributions: Normal
using Random

@testset "formula Gaussian prior-table route refuses weights" begin
    rng = Xoshiro(11)
    p, n = 4, 25
    Y = randn(rng, p, n)
    pri = (; prior = ["normal(0, 2)"], class = ["fixef"], coef = ["all"])
    base = gllvm(@formula(y ~ 1), Y, NamedTuple(); family = Normal(), K = 0, priors = pri)
    @test isfinite(base.logLik)
    for w in (fill(NaN, n), fill(2.0, n), 1.0, ones(p, n))
        @test_throws ArgumentError gllvm(@formula(y ~ 1), Y, NamedTuple();
            family = Normal(), K = 0, priors = pri, weights = w)
        # the matrix door already refused this
        @test_throws ArgumentError fit_gllvm(Y; family = Normal(), K = 0, priors = pri, weights = w)
    end
    msg = try
        gllvm(@formula(y ~ 1), Y, NamedTuple(); family = Normal(), K = 0, priors = pri, weights = fill(2.0, n)); ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("weights are not supported for Gaussian prior tables", msg)
    # `weights = nothing` is still the unweighted fit
    again = gllvm(@formula(y ~ 1), Y, NamedTuple(); family = Normal(), K = 0, priors = pri, weights = nothing)
    @test again.logLik == base.logLik
end
