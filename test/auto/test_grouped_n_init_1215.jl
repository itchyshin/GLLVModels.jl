# Q-F6-4 / Q-F25-4: n_init on the Beta, Gamma, NB1 and Tweedie grouped fitters
# (fit_nb_gllvm_grouped already had it). Default stays one start.
using GLLVModels, Test, Random, Distributions

@testset "grouped fitters: n_init" begin
    rng = Random.Xoshiro(21)
    p, n, K = 5, 30, 1
    Λt = 0.6 .* randn(rng, p, K); z = randn(rng, K, n)
    η = 0.5 .+ Λt * z
    Ycount = [rand(rng, NegativeBinomial(2.0, 2.0 / (2.0 + exp(η[i, j])))) for i in 1:p, j in 1:n]
    Ybeta = [clamp(rand(rng, Beta(3 / (1 + exp(-η[i, j])), 3 / (1 + exp(η[i, j])))), 1e-3, 1 - 1e-3) for i in 1:p, j in 1:n]
    Ygamma = [rand(rng, Gamma(2.0, exp(η[i, j]) / 2.0)) for i in 1:p, j in 1:n]
    Ytw = [rand(rng) < 0.2 ? 0.0 : rand(rng, Gamma(2.0, exp(η[i, j]) / 2.0)) for i in 1:p, j in 1:n]
    kw = (iterations = 80, g_tol = 1e-4)
    same(a, b) = a.loglik == b.loglik && a.β == b.β && a.Λ == b.Λ &&
                 a.converged == b.converged && a.iterations == b.iterations

    cases = [("beta", fit_beta_gllvm_grouped, GLLVModels._fit_beta_gllvm_grouped_start, Ybeta),
             ("gamma", fit_gamma_gllvm_grouped, GLLVModels._fit_gamma_gllvm_grouped_start, Ygamma),
             ("nb1", fit_nb1_gllvm_grouped, GLLVModels._fit_nb1_gllvm_grouped_start, Ycount),
             ("tweedie", fit_tweedie_gllvm_grouped, GLLVModels._fit_tweedie_gllvm_grouped_start, Ytw)]
    for (name, fitter, start, Y) in cases
        @testset "$name" begin
            f1 = fitter(Y; K = K, kw...)
            # default and n_init = 1 are the single-start fit, bit for bit
            @test same(fitter(Y; K = K, n_init = 1, kw...), f1)
            @test same(start(Y; K = K, kw...), f1)
            f5 = fitter(Y; K = K, n_init = 5, kw...)
            @test f5.loglik >= f1.loglik                       # never below the single start
            @test fitter(Y; K = K, n_init = 5, kw...).loglik == f5.loglik   # reproducible
            @test_throws ArgumentError fitter(Y; K = K, n_init = 0)
        end
    end
    # a user Λ_init is start 1 (new on the Gamma and Tweedie fitters)
    Li = fill(0.1, p, K)
    @test fit_gamma_gllvm_grouped(Ygamma; K = K, Λ_init = Li, n_init = 2, kw...).loglik >=
          fit_gamma_gllvm_grouped(Ygamma; K = K, Λ_init = Li, kw...).loglik
    @test_throws ArgumentError fit_tweedie_gllvm_grouped(Ytw; K = K, Λ_init = ones(p + 1, K))
end
