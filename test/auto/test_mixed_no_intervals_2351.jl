# A mixed-family fit has no interval method: confint, vcov, stderror, coeftable and
# coef_table say so with an ArgumentError, not a bare MethodError (refs #2351).
using Test
using GLLVModels
using Distributions
using Random

@testset "mixed fit: interval calls give an ArgumentError (#2351)" begin
    rng = MersenneTwister(2351)
    Y = vcat(Float64.(rand(rng, Poisson(3), 2, 50)), Float64.(rand(rng, Bernoulli(0.4), 2, 50)))
    fit = fit_gllvm(Y; family = [Poisson(), Poisson(), Binomial(), Binomial()], K = 1)
    @test fit isa MixedFamilyFit

    refusal(f) = try
        f()
        nothing
    catch err
        err
    end

    for (name, g) in (("confint", confint), ("vcov", vcov),
                      ("stderror", stderror), ("coeftable", coeftable))
        for call in (() -> g(fit), () -> g(fit, Y), () -> g(fit; y = Y), () -> g(fit, Y; level = 0.9))
            err = refusal(call)
            @test err isa ArgumentError
            err isa ArgumentError && @test startswith(err.msg, "$name: ") &&
                occursin("not available for mixed-family fits", err.msg)
        end
    end
    @test refusal(() -> coef_table(fit, Y)) isa ArgumentError
end
