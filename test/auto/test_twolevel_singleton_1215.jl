using GLLVModels, Test, Random, StableRNGs, Logging

# One observation per individual (lane dec-a-1215, rows Q-F16-5 and Q-F27-4). With no
# individual observed twice only Σ_B + Σ_W enters the likelihood, so the between and the
# within covariances (and the repeatability) are not separately identified. The fit keeps
# its numbers, but must not report converged = true, and says once what is not identified.
@testset "fit_twolevel_gaussian: one observation per individual is not converged" begin
    rng = StableRNG(20261215)
    p, n = 4, 60
    lam = [0.9, 0.6, -0.5, 0.4]
    Y = lam .* randn(rng, 1, n) .+ sqrt(0.5) .* randn(rng, p, n)
    ind = collect(1:n)

    logger = Test.TestLogger(min_level = Logging.Warn)
    fit = with_logger(logger) do
        fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)
    end
    @test !fit.converged
    @test isfinite(fit.loglik)
    @test length(logger.logs) == 1                      # ONE warning
    msg = logger.logs[1].message
    @test occursin("not separately identified", msg) && occursin("repeatability", msg)
    @test all(0 .<= repeatability(fit) .<= 1)

    # the numbers are kept: a different start reaches the same likelihood
    fit2 = with_logger(NullLogger()) do
        fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1, σ²_B_init = 0.1)
    end
    @test !fit2.converged
    @test isapprox(fit.loglik, fit2.loglik; atol = 1e-3)

    # repeated measures (every individual observed twice) are unaffected: no warning
    ind2 = repeat(1:(n ÷ 2), inner = 2)
    logger2 = Test.TestLogger(min_level = Logging.Warn)
    fit3 = with_logger(logger2) do
        fit_twolevel_gaussian(Y, ind2; K_B = 1, K_W = 1)
    end
    @test isempty(logger2.logs)
    @test isfinite(fit3.loglik)
    # one pair among singletons is enough to identify the split: no warning
    ind3 = vcat(1, 1, 2:(n - 1))
    logger3 = Test.TestLogger(min_level = Logging.Warn)
    with_logger(logger3) do
        fit_twolevel_gaussian(Y, ind3; K_B = 1, K_W = 1)
    end
    @test isempty(logger3.logs)
end
