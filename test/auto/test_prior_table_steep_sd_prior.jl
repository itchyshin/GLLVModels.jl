using GLLVModels, Test, Random, Distributions

# The Gaussian intercept-only prior route (fit_gllvm, Normal family, K = 0, priors = table)
# ended in a raw `AssertionError: isfinite(phi_c) && isfinite(dphi_c)` from the Hager-Zhang
# line search when the Gamma prior on the residual SD was steep: gamma(0.8, 1e4),
# gamma(1e-3, 5), gamma(1e-6, 2), gamma(1e-6, 1.0001), gamma(1e6, 1e4). The first trial step
# lands hundreds of units away in log sigma, where sigma is still positive and finite but
# the objective is of order 1e123 or more with a NaN or infinite derivative; the failure
# sentinel (1e12) was also below those values. gllvmTMB converges on all five.
#
# With no prior on the intercepts they stay at the trait means, and the MAP residual SD is
# the positive root of  b s^3 + (N - a + 1) s^2 - SS = 0  (a = shape, b = shape / mean,
# N cells, SS the residual sum of squares).

@testset "Gaussian prior table: steep Gamma prior on the residual SD" begin
    rng = MersenneTwister(7)
    p, n = 3, 40
    Y = [0.25, -0.3, 1.2] .+ 0.75 .* randn(rng, p, n)
    N = length(Y)
    SS = sum(abs2, Y .- sum(Y; dims = 2) ./ n)

    function map_sigma(mean_sd, shape)
        b = shape / mean_sd
        h(s) = b * s^3 + (N - shape + 1) * s^2 - SS
        lo, hi = 1e-12, 1.0
        while h(hi) < 0
            hi *= 2
        end
        for _ in 1:200
            mid = (lo + hi) / 2
            h(mid) < 0 ? (lo = mid) : (hi = mid)
        end
        return (lo + hi) / 2
    end

    for (mean_sd, shape) in ((0.8, 10.0), (0.8, 1e4), (1e-3, 5.0), (1e-6, 2.0),
                             (1e-6, 1.0001), (1e6, 1e4))
        @testset "gamma($mean_sd, $shape)" begin
            tab = (prior = ["gamma($mean_sd, $shape)"], class = ["residual_sd"],
                   coef = ["(Intercept)"], dpar = ["sigma"], scale = ["natural_sd"])
            fit = fit_gllvm(Y; family = Normal(), K = 0, priors = tab)    # was an AssertionError
            @test fit.converged
            @test fit.pars.σ_eps ≈ map_sigma(mean_sd, shape) rtol = 1e-6
            @test fit.pars.β ≈ vec(sum(Y; dims = 2) ./ n) atol = 1e-6
        end
    end

    @testset "an overflowing trial point is the failure sentinel" begin
        tab = (prior = ["gamma(0.8, 1e4)"], class = ["residual_sd"],
               coef = ["(Intercept)"], dpar = ["sigma"], scale = ["natural_sd"])
        res = GLLVModels._resolve_gaussian_intercept_prior_table(tab, p)
        β = vec(sum(Y; dims = 2) ./ n)
        for logσ in (-300.0, 275.0, 700.0)
            @test GLLVModels._gllvm_gaussian_intercept_prior_objective(vcat(β, logσ), Y, res) ==
                  GLLVModels._NLL_SENTINEL
        end
        @test GLLVModels._gllvm_gaussian_intercept_prior_objective(vcat(β, log(0.8)), Y, res) < 1e6
    end
end
