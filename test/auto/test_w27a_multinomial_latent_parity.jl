module TestW27AMultinomialLatentParity
using Test
using GLLVModels

@testset "Wave 27A multinomial latent parity" begin
    y = [1, 2, 3, 2, 1, 3, 1, 2, 3, 1, 2, 3]
    site = repeat([-4, 0, 7], inner = 4)
    train(y, site; kwargs...) = fit_multinomial_gllvm_latent(y; site, kwargs...)
    ll(y, site; kwargs...) = multinomial_latent_marginal_loglik(
        y, site, [0.1, -0.2], [0.4, 0.5]; kwargs...)

    @testset "draws, contrasts and model summary" begin
        f = train(y, site)
        @test f.n_categories == 3
        @test f.n_sites == 3
        @test f.marginal === :Laplace
        @test f.link isa LogitLink
        @test f.theta_packed == [f.β; f.λ]
        @test StatsAPI.nobs(f) == length(y)
        @test StatsAPI.dof(f) == 4
        @test StatsAPI.coef(f) == f.β
        @test StatsAPI.coef(f) !== f.β
        @test GLLVModels.isconverged(f) === f.converged
        @test isfinite(f.loglik)
        @test StatsAPI.loglikelihood(f) == f.loglik
        @test StatsAPI.aic(f) ≈ 8 - 2 * f.loglik
        @test StatsAPI.bic(f) ≈ 4 * log(length(y)) - 2 * f.loglik
        @test StatsAPI.bic(f, 20) ≈ 4 * log(20) - 2 * f.loglik
        @test_throws "n must be positive" StatsAPI.bic(f, 0)
        @test occursin("K=3, sites=3, d=1, Laplace", repr(f))
        old = MultinomialLatentFit(f.β, f.λ, 3, 3, f.link, f.loglik, false,
                                   0, f.theta_packed, :Laplace)
        @test !GLLVModels.isconverged(old)
        @test occursin("NOT CONVERGED", repr(old))
        @test_throws "observation count unavailable" StatsAPI.nobs(old)
        @test_throws "use bic(fit, n)" StatsAPI.bic(old)
        @test_logs (:warn, r"converged == false") StatsAPI.bic(old, length(y))
        @test StatsAPI.bic(old, length(y)) == StatsAPI.bic(f)
        @test train(float.(y), float.(site); d = 1.0, num_lv = 1,
                    n_categories = 3).theta_packed ≈ f.theta_packed
    end

    @testset "rank and link" begin
        for key in (:K, :d, :num_lv)
            for rank in (-1, 0, 2, 20)
                @test_throws "one latent factor" train(y, site; key => rank)
            end
            for rank in (missing, 1.2, Inf, NaN, "1", big(2)^80)
                @test_throws "$key must be a finite integer" train(y, site; key => rank)
            end
        end
        @test_throws "disagree" train(y, site; K = 2, num_lv = 1)
        @test_throws "disagree" train(y, site; num_lv = 2, d = 1)
        @test_throws "only LogitLink" train(y, site; link = LogLink())
    end

    @testset "response and grouping" begin
        for fn in (train, ll)
            @test_throws "empty response" fn(Int[], Int[])
            @test_throws "K ≥ 3" fn(ones(Int, 12), site)
            @test_throws "K ≥ 3" fn([1, 2], [1, 1])
            @test_throws "found y=4" fn([1, 2, 4], [1, 1, 1]; n_categories = 3)
            for bad in (missing, 1.1, Inf, NaN)
                @test_throws "n_categories must be a finite integer" fn(y, site; n_categories = bad)
                @test_throws "site must be a finite integer" fn(y, [bad; site[2:end]])
            end
            for bad in (missing, -1, 0, 1.1, Inf, NaN)
                @test_throws "multinomial requires y" fn([bad; y[2:end]], site)
            end
            @test_throws DimensionMismatch fn(y, Int[])
            @test_throws "site length 11" fn(y, site[2:end])
        end
        @test_throws "baseline category 1 is unobserved" train([2, 3, 3], [1, 1, 1])
        @test_throws "category 2 is unobserved" train([1, 3, 3], [1, 1, 1])
        @test_throws "more categories than observations" train([1, 2, 10^9], [1, 1, 1])
        @test_throws "every site has one observation" train(y, eachindex(y))
        @test isfinite(ll([3, 3, 3], [1, 1, 1]))
        @test ll(y, site) ≈ ll(y, repeat(1:3, inner = 4))
        @test ll(y, site) ≈ ll(y, Union{Missing, Int}[site...])
        @test_throws "β length" multinomial_latent_marginal_loglik(y, site, [1.], [1., 2.])
        @test_throws "λ length" multinomial_latent_marginal_loglik(y, site, [1., 2.], [1.])
    end
end
end
