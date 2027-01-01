# refs gllvmTMB #2323, #2324: the fixed residual SD comes from the smallest
# within-trait SD, not from sd(y) pooled over traits.
using Test
using GLLVModels
using GLLVModels: gllvm_tmb_wide
using Random
using Statistics: std

@testset "sigma_eps pin from the within-trait SD (refs r2323)" begin
    pin = GLLVModels._sigma_eps_pin
    y = [1.0, 2, 3, 100, 120, 140, 7, 7, 7, 5]
    trait = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4]
    # Trait 3 is constant and trait 4 has one value: neither sets the scale.
    @test pin(y, trait) == 1e-3
    @test pin([7.0, 7, 5], [1, 1, 2]) == 1e-6

    rng = MersenneTwister(11)
    n = 100
    z = randn(rng, n)
    Y = z * [0.8 0.6 -0.5 0.7] .+ 0.5 .* randn(rng, n, 4)
    Y[:, 4] .*= 0.1
    want = 1e-3 * minimum(std(c) for c in eachcol(Y))
    base = gllvm_tmb_wide(Y; d = 1)
    shifted = gllvm_tmb_wide(Y .+ [0.0 10 100 1000]; d = 1)
    @test base.fixed_residual_sd == want
    @test isapprox(shifted.fixed_residual_sd, want; rtol = 1e-10)
    @test isapprox(shifted.loglik, base.loglik; rtol = 1e-5)
    @test GLLVModels._slc_twolevel_sigma_eps(permutedims(Y)) == want
end
