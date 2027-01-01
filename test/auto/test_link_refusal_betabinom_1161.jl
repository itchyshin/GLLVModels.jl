# Beta-binomial fitters refuse a link they do not support (refs #1161).
using Test, GLLVModels, Random

@testset "beta-binomial refuses unsupported links (#1161)" begin
    rng = MersenneTwister(1161)
    N = fill(10, 3, 30)
    Yb = rand(rng, 0:10, 3, 30)

    bad = (IdentityLink(), LogLink(), GLLVModels.InverseLink())
    fitters = (
        l -> fit_beta_binomial_gllvm(Yb; K = 1, N = N, link = l),
        l -> GLLVModels.fit_beta_binomial_gllvm_grouped(Yb; K = 1, N = N, link = l),
        l -> GLLVModels.fit_beta_binomial_gllvm_grouped_cov(Yb; X = randn(rng, 3, 30, 1),
                                                            K = 1, N = N, link = l),
        l -> fit_gllvm(Yb; family = GLLVModels.BetaBinom(), K = 1, N = N, link = l),
    )
    for fit in fitters, l in bad
        @test_throws ArgumentError fit(l)
    end

    # The supported links still fit.
    for l in (LogitLink(), ProbitLink(), CLogLogLink())
        @test isfinite(fit_beta_binomial_gllvm(Yb; K = 1, N = N, link = l).loglik)
    end
end
