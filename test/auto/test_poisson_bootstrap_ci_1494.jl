# refs #1494 — bootstrap_ci dispatches on PoissonFit and sibling Laplace family fits
# that already support confint(fit, Y; method = :bootstrap).
using Test
using GLLVModels
using GLLVModels: bootstrap_ci, confint,
    PoissonFit, BinomialFit, NBFit, NB1Fit, GP1Fit, BetaFit, GammaFit,
    ExponentialFit, TweedieFit, BetaBinomialFit, RowRandomFit,
    LognormalFit, TruncatedPoissonFit, TruncatedNegBin2Fit, StudentTFit,
    CensoredPoissonFit, ZIPFit, ZINBFit, GllvmFit
using Random
using Distributions: Poisson

@testset "bootstrap_ci PoissonFit and sibling family fits (#1494)" begin
    rng = MersenneTwister(1494)
    p, n, K = 3, 40, 1
    lam = [0.7, 0.5, -0.6]
    b = [0.9, 0.5, 1.1]
    Y = Matrix{Int}(undef, p, n)
    for s in 1:n
        z = randn(rng)
        for t in 1:p
            Y[t, s] = rand(rng, Poisson(exp(b[t] + lam[t] * z)))
        end
    end
    fit = fit_poisson_gllvm(Y; K = K)
    @test fit isa PoissonFit

    # `method` is locked to :bootstrap and cannot be overridden via kwargs.
    @test_throws "method must be :bootstrap" bootstrap_ci(fit, Y; method = :wald,
        parm = "beta[1]", n_boot = 2, seed = 1)
    @test_throws ArgumentError bootstrap_ci(fit, Y; n_boot = 0)

    ci_conf = confint(fit, Y; method = :bootstrap, n_boot = 20, seed = 2)
    ci_boot = bootstrap_ci(fit, Y; n_boot = 20, seed = 2)
    @test ci_boot.method === :bootstrap
    @test ci_boot.term == ci_conf.term
    @test isequal(ci_boot.estimate, ci_conf.estimate)
    @test isequal(ci_boot.lower, ci_conf.lower)
    @test isequal(ci_boot.upper, ci_conf.upper)
    @test ci_boot.n_converged == ci_conf.n_converged
    @test 0 <= ci_boot.n_converged <= 20

    sub_conf = confint(fit, Y; method = :bootstrap, parm = "beta[1]", n_boot = 12, seed = 3)
    sub_boot = bootstrap_ci(fit, Y; parm = "beta[1]", n_boot = 12, seed = 3)
    @test sub_boot.method === :bootstrap
    @test sub_boot.term == ["beta[1]"]
    @test sub_boot.term == sub_conf.term
    @test isequal(sub_boot.estimate, sub_conf.estimate)
    @test isequal(sub_boot.lower, sub_conf.lower)
    @test isequal(sub_boot.upper, sub_conf.upper)
    @test sub_boot.n_converged == sub_conf.n_converged

    for T in (PoissonFit, BinomialFit, NBFit, NB1Fit, GP1Fit, BetaFit, GammaFit,
              ExponentialFit, TweedieFit, BetaBinomialFit, RowRandomFit,
              LognormalFit, TruncatedPoissonFit, TruncatedNegBin2Fit,
              StudentTFit, ZIPFit, ZINBFit)
        @test hasmethod(bootstrap_ci, Tuple{T, AbstractMatrix})
    end
    @test !hasmethod(bootstrap_ci, Tuple{CensoredPoissonFit, AbstractMatrix})
    @test hasmethod(bootstrap_ci, Tuple{GllvmFit})

    amb = detect_ambiguities(GLLVModels; recursive = false)
    @test isempty([pair for pair in amb if pair[1].name === :bootstrap_ci || pair[2].name === :bootstrap_ci])
end
