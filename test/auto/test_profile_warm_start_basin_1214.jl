using GLLVModels, Test

# `confint(fit, Y; method = :profile)`: a bound must sit where the profile deviance crosses
# the chi-square cutoff. The search evaluates the deviance by a constrained refit started
# from the previous solution on that side. When the refit at the outer bracket point ended in
# another local optimum (runaway loadings; common on binary, Beta and ordinal fits), every
# later refit started there and reported a deviance above the cutoff, the root search
# collapsed onto the inner end of the bracket, and that end, the Wald bound, came back with
# status `:profile`. On the Bernoulli probit data below the upper bound of `beta[3]` was
# 0.7371 (Wald 0.7371) where the profile deviance is 2.99; the crossing is near 0.81.
#
# Data are written out (4 traits x 60 sites, K = 1) so the test does not depend on an RNG.
const _PROF_BERN_1214 = (
    "010000110111101011000000010001111111100010101111010100101101",
    "001010010001001001010100111011111111111010010111010100001011",
    "111010110011111011010001011000011111101010010111100111010011",
    "001010111011111111110101111011101111111110110111110111111111",
)
const _PROF_ORD_1214 = (
    "122232232112123212131312212221113323123231322213323313121113",
    "311123232133223113232112221333233231333222232332121213332323",
    "221122332221222113131222323331323333323233333332112332222223",
    "312223233213331223333333113233333333333313133332133223332323",
)

@testset "profile intervals: a bound is where the deviance crosses the cutoff (f8-25 second pass)" begin
    cutoff = 3.841458820694124                      # qchisq(0.95, 1)
    tomat(rows) = [parse(Int, rows[t][s]) for t in 1:4, s in 1:60]
    # Profile deviance at `c` for term `nm`, by a constrained refit from the fitted values.
    function deviance_at(fit, Y, nm, c)
        ad = GLLVModels._family_ci(fit, Y)
        j = findfirst(==(nm), ad.names)
        start = vcat(ad.θ[1:(j - 1)], ad.θ[(j + 1):end])
        ll, ok, _ = GLLVModels._family_profile_refit(ad, j, c, start)
        return ok ? 2 * (-ad.nll(ad.θ) - ll) : NaN
    end

    @testset "Bernoulli probit" begin
        Y = tomat(_PROF_BERN_1214)
        fit = fit_gllvm(Y; family = GLLVModels.Binomial(), K = 1, link = GLLVModels.ProbitLink())
        @test fit.converged
        w = confint(fit, Y; method = :wald, parm = ["beta[1]", "beta[3]"])
        ci = confint(fit, Y; method = :profile, parm = ["beta[1]", "beta[3]"])
        @test ci.status == [:profile, :profile]
        for (k, nm) in enumerate(("beta[1]", "beta[3]"))
            @test ci.lower[k] < ci.estimate[k] < ci.upper[k]
            @test isapprox(deviance_at(fit, Y, nm, ci.lower[k]), cutoff; atol = 0.02)
            @test isapprox(deviance_at(fit, Y, nm, ci.upper[k]), cutoff; atol = 0.02)
        end
        # the two bounds that used to be the Wald bounds lie outside them
        @test ci.upper[2] > w.upper[2] + 0.03       # beta[3]: 0.737 before, near 0.81
        @test ci.lower[1] < w.lower[1] - 0.002      # beta[1]: -0.3124 before, near -0.318
    end

    @testset "ordinal probit, per-trait cutpoints" begin
        Y = tomat(_PROF_ORD_1214)
        fit = fit_ordinal_gllvm_pertrait(Y; K = 1, link = GLLVModels.ProbitLink())
        ci = confint(fit, Y; method = :profile, parm = "beta[1]")
        @test ci.status == [:profile]
        @test isapprox(deviance_at(fit, Y, "beta[1]", ci.lower[1]), cutoff; atol = 0.02)
        @test isapprox(deviance_at(fit, Y, "beta[1]", ci.upper[1]), cutoff; atol = 0.02)
    end

    @testset "a well-behaved profile is unchanged (Poisson)" begin
        Yp = [(7t + 3s + t * s) % 5 + (s % 3 == 0 ? 2 : 0) for t in 1:4, s in 1:60]
        fit = fit_gllvm(Yp; family = GLLVModels.Poisson(), K = 1)
        ci = confint(fit, Yp; method = :profile, parm = "beta[1]")
        @test ci.status == [:profile]
        @test isapprox(deviance_at(fit, Yp, "beta[1]", ci.lower[1]), cutoff; atol = 0.02)
        @test isapprox(deviance_at(fit, Yp, "beta[1]", ci.upper[1]), cutoff; atol = 0.02)
    end
end
