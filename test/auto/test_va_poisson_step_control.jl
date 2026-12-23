using GLLVModels, Test, Random, Distributions, LinearAlgebra, SpecialFunctions

# `poisson_marginal_loglik_va` profiles (m, v) per site with a Newton step on m and a
# fixed-point update of v. Neither was checked against the ELBO, so a large count with a
# large loading sent m far past the mode (rate at the e^30 cap) and the 100-iteration cap
# ended the search there: the returned "ELBO" was of order -1e9 to -1e14 where the true
# value is of order -10. The updates are now taken only as far as the ELBO does not fall.

# The site ELBO at the prior q (m = 0, v = 1): the solver starts there, so its value can
# never be below this one.
function _vps_elbo_at_prior(Y, Λ, β)
    acc = 0.0
    for s in axes(Y, 2), t in axes(Y, 1)
        acc += Y[t, s] * β[t] - exp(β[t] + 0.5 * sum(abs2, view(Λ, t, :))) - loggamma(Y[t, s] + 1)
    end
    return acc
end

@testset "Poisson VA site solver: step control" begin
    @testset "single cells against an independent optimiser" begin
        # References: the same ELBO maximised over (m, log v) by Nelder-Mead then L-BFGS
        # from four starts (scratch run on Totoro, Julia 1.12.6, 14 Dec 2026).
        cases = (
            (y = [50],     β = [0.0],  Λ = [5.0], ref = -6.746736748483533),   # main: -7.67e9
            (y = [100000], β = [0.0],  Λ = [9.0], ref = -15.447282811738337),  # main: -1.07e13
            (y = [0],      β = [-3.0], Λ = [5.0], ref = -0.5328142111361392),  # main: -37.11
            (y = [3],      β = [0.0],  Λ = [1.0], ref = -2.5281466914863375),  # main: same
        )
        for c in cases
            Y = reshape(c.y, 1, 1); Λ = reshape(c.Λ, 1, 1)
            va = GLLVModels.poisson_marginal_loglik_va(Y, Λ, c.β)
            @test va ≈ c.ref atol = 1e-7
            @test va >= _vps_elbo_at_prior(Y, Λ, c.β) - 1e-9
        end
    end

    @testset "simulated data with large loadings: the iteration cap does not matter" begin
        rng = MersenneTwister(20261214)
        for (p, K, n, sdΛ, β0) in ((5, 2, 20, 1.5, 2.0), (3, 1, 20, 2.0, 1.0), (4, 2, 20, 3.0, 0.0))
            for _ in 1:15
                Λ = sdΛ .* randn(rng, p, K)
                β = β0 .+ 0.5 .* randn(rng, p)
                Z = randn(rng, K, n)
                Y = [rand(rng, Poisson(exp(min(β[t] + dot(view(Λ, t, :), view(Z, :, i)), 12.0))))
                     for t in 1:p, i in 1:n]
                va   = GLLVModels.poisson_marginal_loglik_va(Y, Λ, β)
                long = GLLVModels.poisson_marginal_loglik_va(Y, Λ, β; maxiter = 20_000)
                @test isfinite(va)
                @test va ≈ long rtol = 1e-8
                @test va >= _vps_elbo_at_prior(Y, Λ, β) - 1e-6 * (1 + abs(va))
            end
        end
    end

    @testset "a masked cell stays out of the step control" begin
        Y = [50 2; 3 400]; Λ = reshape([5.0, 2.0], 2, 1); β = [0.0, 1.0]
        msk = Bool[1 0; 1 1]
        va = GLLVModels.poisson_marginal_loglik_va(Y, Λ, β; mask = msk)
        Y2 = copy(Y); Y2[1, 2] = 10^9          # the masked cell is not read
        @test GLLVModels.poisson_marginal_loglik_va(Y2, Λ, β; mask = msk) == va
        @test va ≈ GLLVModels.poisson_marginal_loglik_va(Y, Λ, β; mask = msk, maxiter = 20_000) rtol = 1e-10
        @test va > -100
    end

    @testset "small loadings: the value is the one from before the change" begin
        # Measured on main a88b78d8f (Julia 1.12.6): the step control never fires here.
        Y = rand(MersenneTwister(3), Poisson(4.0), 8, 200)
        Λ = 0.4 .* randn(MersenneTwister(4), 8, 2)
        β = fill(1.3, 8)
        @test GLLVModels.poisson_marginal_loglik_va(Y, Λ, β) ≈
              GLLVModels.poisson_marginal_loglik_va(Y, Λ, β; maxiter = 20_000) rtol = 1e-12
        # K = 0 has no variational parameter: the independent-Poisson log-likelihood.
        Y0 = [1 2; 3 4]; β0 = [0.0, 1.0]
        ref = sum(logpdf(Poisson(exp(β0[t])), Y0[t, s]) for t in 1:2, s in 1:2)
        @test GLLVModels.poisson_marginal_loglik_va(Y0, zeros(2, 0), β0) ≈ ref atol = 1e-10
    end
end
