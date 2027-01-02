using GLLVModels, Test, Random, LinearAlgebra, Logging

# The data check on the Gaussian profile and Wald routes: data of the right shape
# that do not reproduce fit.logLik at the fitted parameters (either direction)
# warn and still return, so a rounded copy of the fit's data is never refused.
@testset "Gaussian profile and Wald data check warns (1215)" begin
    rng = MersenneTwister(1215)
    p, n = 4, 50
    y = reshape([1.0, 0.8, -0.6, 0.4], p, 1) * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    fit = fit_gaussian_gllvm(y; K = 1)
    warned = (:warn, r"do not reproduce")

    @testset "profile_ci" begin
        ok = @test_logs min_level = Logging.Warn profile_ci(fit, 1; y = y)
        @test ok.method === :profile
        for other in (y[:, 1:40], y .+ 1.0, 3 .* y)
            @test_logs warned match_mode = :any profile_ci(fit, 1; y = other)
        end
        @test_logs warned match_mode = :any tmbprofile_wrapper(fit, 1; y = y[:, 1:40])
        @test tmbprofile_wrapper(fit, 1; y = y).lower == ok.lower
        # a copy rounded after the fit is accepted
        @test profile_ci(fit, 1; y = round.(y; digits = 2)).method === :profile
    end

    @testset "Wald confint and vcov" begin
        c = @test_logs min_level = Logging.Warn confint(fit, y)
        @test c.pd_hessian && all(isfinite, c.lower) && all(isfinite, c.upper)
        for other in (3 .* y, y[:, 1:10])
            @test_logs warned match_mode = :any confint(fit, other)
            @test_logs warned match_mode = :any vcov(fit, other)
        end
        r = confint(fit, round.(y; digits = 2))
        @test r.pd_hessian && isapprox(r.lower, c.lower; atol = 0.05)
        @test size(vcov(fit, y)) == (length(c.term), length(c.term))
    end
end
