using GLLVModels, Test, Random, Distributions

# fit_beta_binomial_gllvm with one trial per observed cell: the beta-binomial pmf is
# Bernoulli(mu) for every phi, so phi is not identified. The fit keeps its numbers,
# reports converged = false and warns once, naming phi.

function _bbn1_binary(; p = 5, n = 120, seed = 11)
    rng = MersenneTwister(seed)
    z = randn(rng, n)
    lam = [1.0, -0.8, 0.6, 0.9, -0.5][1:p]
    b = [0.2, -0.3, 0.5, 0.0, -0.6][1:p]
    return [rand(rng) < 1 / (1 + exp(-(b[t] + lam[t] * z[i]))) ? 1 : 0 for t in 1:p, i in 1:n]
end

@testset "beta-binomial with N <= 1 everywhere: phi not identified (dec-a-1215 bbn1)" begin
    Y = _bbn1_binary()
    f = @test_logs (:warn, r"every observed cell has N <= 1.*φ is not identified") fit_beta_binomial_gllvm(Y; K = 1)
    @test f.converged == false
    @test f.φ ≈ 10.0 atol = 1e-6                       # the start value, unchanged
    @test isfinite(f.loglik)
    fb = fit_binomial_gllvm(Y; K = 1)
    @test f.loglik ≈ fb.loglik atol = 1e-3             # same likelihood as the Bernoulli fit

    # an explicit all-ones N takes the same route
    f1 = @test_logs (:warn, r"φ is not identified") fit_beta_binomial_gllvm(Y; K = 1, N = fill(1, size(Y)))
    @test f1.converged == false

    # a masked cell with N > 1 does not count: only observed cells decide
    Nm = fill(1, size(Y)); Nm[1, 1] = 5
    mk = trues(size(Y)); mk[1, 1] = false
    f2 = @test_logs (:warn, r"φ is not identified") fit_beta_binomial_gllvm(Y; K = 1, N = Nm, mask = mk)
    @test f2.converged == false
end

@testset "beta-binomial with N > 1: no warning, verdict unchanged (dec-a-1215 bbn1)" begin
    rng = MersenneTwister(5)
    p, n = 4, 60
    z = randn(rng, n)
    lam = [0.9, -0.7, 0.6, 0.5]; b = [0.1, -0.2, 0.3, 0.0]
    N = fill(8, p, n)
    Y = [rand(rng, BetaBinomial(8, (1 / (1 + exp(-(b[t] + lam[t] * z[i])))) * 12.0,
                                (1 - 1 / (1 + exp(-(b[t] + lam[t] * z[i])))) * 12.0)) for t in 1:p, i in 1:n]
    f = @test_logs fit_beta_binomial_gllvm(Y; K = 1, N = N)
    @test f.converged
    @test f.φ != 10.0
end

@testset "beta-binomial grouped: a group with N <= 1 is not identified (dec-a-1215 bbn1)" begin
    Y = _bbn1_binary()
    f = @test_logs (:warn, r"dispersion group\(s\) 1, 2, 3, 4, 5 has N <= 1") match_mode = :any fit_beta_binomial_gllvm_grouped(Y; K = 1)
    @test f.converged == false
    @test isfinite(f.loglik)

    # one group with one trial, the other with 8: only that group is named
    rng = MersenneTwister(17)
    p, n = 4, 80
    z = randn(rng, n)
    lam = [0.9, -0.7, 0.6, 0.5]; b = [0.1, -0.2, 0.3, 0.0]
    N = [t <= 2 ? 1 : 8 for t in 1:p, i in 1:n]
    Ym = [let m = 1 / (1 + exp(-(b[t] + lam[t] * z[i])))
              rand(rng, BetaBinomial(N[t, i], 12m, 12(1 - m)))
          end for t in 1:p, i in 1:n]
    g = @test_logs (:warn, r"dispersion group\(s\) 1 has N <= 1") match_mode = :any fit_beta_binomial_gllvm_grouped(Ym; K = 1, N = N, group = [1, 1, 2, 2])
    @test g.converged == false

    h = @test_logs fit_beta_binomial_gllvm_grouped(Ym; K = 1, N = fill(8, p, n) , group = [1, 1, 2, 2])
    @test h isa GLLVModels.BetaBinomialGroupedFit
end

@testset "beta-binomial with N <= 1: bootstrap bounds are NaN (dec-a-1215 bbn1)" begin
    Y = _bbn1_binary()
    f = fit_beta_binomial_gllvm(Y; K = 1)
    ci = confint(f, Y; method = :bootstrap, n_boot = 4, seed = 1)
    @test all(isnan, ci.lower) && all(isnan, ci.upper)
end
