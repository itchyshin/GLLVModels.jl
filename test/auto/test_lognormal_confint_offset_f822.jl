using GLLVModels, Test, Random, LinearAlgebra

# confint / vcov on a one-part Lognormal fit made with an offset.
#
# `fit_lognormal_gllvm(Y; offset = O)` fits log(y) = β + O + Λz + ε. Before this fix the
# interval code rebuilt the objective from Y alone: `confint(fit, Y)` returned intervals for
# a model the fit was not made with (no error), and `confint(fit, Y; offset = O)` was refused
# with "its fitter takes no offset". The model with an offset is exactly the model without
# one for the response y · exp(−O), so that fit gives the reference values.
@testset "Lognormal confint/vcov honour the fit's offset (f8-22)" begin
    G = GLLVModels
    Random.seed!(2214)
    p, n, K = 4, 60, 1
    z = randn(n); lam = [0.7, -0.5, 0.4, 0.3]
    O = 0.5 .* randn(p, n)
    Y = exp.(0.3 .+ lam * z' .+ O .+ 0.4 .* randn(p, n))
    Yo = Y ./ exp.(O)

    fit  = G.fit_lognormal_gllvm(Y; K = K, offset = O)
    fit0 = G.fit_lognormal_gllvm(Yo; K = K)
    @test fit.β ≈ fit0.β atol = 1e-10
    @test fit.loglik ≈ fit0.loglik - sum(O) atol = 1e-8

    @testset "Wald: same intervals as the offset-removed fit" begin
        r  = G.confint(fit, Y; offset = O)
        r0 = G.confint(fit0, Yo)
        @test r.term == r0.term
        @test all(isfinite, r.lower) && all(isfinite, r.upper)
        @test r.estimate ≈ r0.estimate atol = 1e-10
        @test r.lower ≈ r0.lower atol = 1e-6
        @test r.upper ≈ r0.upper atol = 1e-6
        @test G.vcov(fit, Y; offset = O) ≈ G.vcov(fit0, Yo) atol = 1e-8
    end

    @testset "a constant added to the offset moves the intercepts only" begin
        fitc = G.fit_lognormal_gllvm(Y; K = K, offset = O .+ 1.0)
        r  = G.confint(fit, Y; offset = O)
        rc = G.confint(fitc, Y; offset = O .+ 1.0)
        @test (rc.upper .- rc.lower) ≈ (r.upper .- r.lower) rtol = 1e-5
        @test rc.estimate[1:p] ≈ r.estimate[1:p] .- 1.0 atol = 1e-8
        @test rc.estimate[(p + 1):end] ≈ r.estimate[(p + 1):end] atol = 1e-6
    end

    @testset "an offset fit without its offset is refused, not answered" begin
        @test_throws ArgumentError G.confint(fit, Y)
        @test_throws ArgumentError G.vcov(fit, Y)
        @test_throws ArgumentError G.confint(fit, Y; offset = O .+ 0.3 .* randn(p, n))
        # and a fit made without an offset is refused one
        @test_throws ArgumentError G.confint(fit0, Yo; offset = O)
    end

    @testset "profile and bootstrap use the offset" begin
        pr  = G.confint(fit, Y; offset = O, method = :profile, parm = ["sigma"])
        pr0 = G.confint(fit0, Yo; method = :profile, parm = ["sigma"])
        @test pr.lower ≈ pr0.lower atol = 1e-5
        @test pr.upper ≈ pr0.upper atol = 1e-5
        b  = G.confint(fit, Y; offset = O, method = :bootstrap, n_boot = 30, seed = 7)
        b0 = G.confint(fit0, Yo; method = :bootstrap, n_boot = 30, seed = 7)
        @test b.lower ≈ b0.lower atol = 1e-5
        @test b.upper ≈ b0.upper atol = 1e-5
    end

    @testset "no offset: unchanged" begin
        r0 = G.confint(fit0, Yo)
        @test all(isfinite, r0.lower) && all(r0.lower .< r0.estimate .< r0.upper)
    end
end
