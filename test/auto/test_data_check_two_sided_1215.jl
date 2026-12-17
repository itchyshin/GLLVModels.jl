using GLLVModels, Test, Random, LinearAlgebra

# The data check on the Gaussian profile and Wald routes is two-sided: the
# log-likelihood of the supplied y, X, Σ_phy at the fitted parameters must equal
# fit.logLik (relative 1e-6). A subset of the sites scores ABOVE the fit and used to
# return a wrong interval (profile_ci: with a negative-deviance warning; Wald:
# silently, pd_hessian = true); a rescaled y gave a narrow wrong Wald interval.
@testset "Gaussian profile and Wald data check is two-sided (1215)" begin
    rng = MersenneTwister(1215)
    p, n = 4, 50
    y = reshape([1.0, 0.8, -0.6, 0.4], p, 1) * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    fit = fit_gaussian_gllvm(y; K = 1)

    @testset "profile_ci" begin
        ok = profile_ci(fit, 1; y = y)
        @test ok.method === :profile
        @test_throws ArgumentError profile_ci(fit, 1; y = y[:, 1:40])
        @test_throws ArgumentError profile_ci(fit, 1; y = y .+ 1.0)
        @test_throws ArgumentError profile_ci(fit, 1; y = 3 .* y)
        @test_throws ArgumentError tmbprofile_wrapper(fit, 1; y = y[:, 1:40])
        @test tmbprofile_wrapper(fit, 1; y = y).lower == ok.lower
        e = try profile_ci(fit, 1; y = y[:, 1:40]) catch err; err end
        @test occursin("where the fit reports", e.msg)
    end

    @testset "Wald confint and vcov" begin
        c = confint(fit, y)
        @test c.pd_hessian && all(isfinite, c.lower) && all(isfinite, c.upper)
        for bad in (3 .* y, y[:, 1:10])   # y .+ 1 has a non-PD Hessian: all-NaN row, as before
            @test_throws ArgumentError confint(fit, bad)
            @test_throws ArgumentError confint(fit, bad; parm = "sigma_eps")
            @test_throws ArgumentError vcov(fit, bad)
        end
        e = try confint(fit, 3 .* y) catch err; err end
        @test e isa ArgumentError && occursin("not the data", e.msg)
        @test confint(fit, y).lower == c.lower
        @test size(vcov(fit, y)) == (length(c.term), length(c.term))
    end
end
