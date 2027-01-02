# refs #2173: n_init on family fitters that previously lacked the keyword.
# Default stays one start. Prefixed helpers keep names local to this file.
using GLLVModels, Test, Random, Distributions

function _ninit2173_seedL(p, K, s)
    L = 0.3 .* randn(Xoshiro(915 + s), p, K)
    for k in 1:K, i in 1:min(k - 1, p)
        L[i, k] = 0.0
    end
    return L
end

function _ninit2173_tri(p, K, v)
    L = fill(Float64(v), p, K)
    for k in 1:K, i in 1:min(k - 1, p)
        L[i, k] = 0.0
    end
    return L
end

_ninit2173_same(a, b) =
    a.loglik == b.loglik && a.converged == b.converged && a.iterations == b.iterations

# Selection prefers a converged fit, then the higher log-likelihood.
function _ninit2173_not_worse(best, base)
    best.converged == base.converged || return best.converged
    return best.loglik >= base.loglik - 1e-8
end

function _ninit2173_design(seed; p = 4, n = 18, K = 2, scale = 0.9, shift = 0.25)
    rng = Xoshiro(seed)
    Λ = scale .* randn(rng, p, K)
    z = randn(rng, K, n)
    η = shift .+ Λ * z
    return rng, η, p, n, K
end

function _ninit2173_small(seed; p = 4, n = 16, K = 1)
    rng = Xoshiro(seed)
    Λ = 0.6 .* randn(rng, p, K)
    z = randn(rng, K, n)
    η = 0.3 .+ Λ * z
    return rng, η, p, n, K
end

@testset "n_init family coverage (#2173)" begin
    kw = (iterations = 30, g_tol = 1e-4)
    rng, η, p, n, K = _ninit2173_small(4)
    Ytp = [max(1, rand(rng, Poisson(exp(η[i, j])))) for i in 1:p, j in 1:n]
    Yb = [rand(rng, Bernoulli(1 / (1 + exp(-η[i, j])))) for i in 1:p, j in 1:n]
    Yo = [clamp(round(Int, 2 + η[i, j]), 1, 3) for i in 1:p, j in 1:n]
    Yz = [rand(rng) < 0.3 ? 0 : rand(rng, Poisson(exp(η[i, j]))) for i in 1:p, j in 1:n]
    Yd = [rand(rng) < 0.3 ? 0.0 : exp(η[i, j] + 0.2 * randn(rng)) for i in 1:p, j in 1:n]
    Yg = [rand(rng, Gamma(2.0, exp(η[i, j]) / 2)) for i in 1:p, j in 1:n]
    Ybe = [clamp(rand(rng, Beta(3 / (1 + exp(-η[i, j])), 3 / (1 + exp(η[i, j])))), 1e-3, 1 - 1e-3)
           for i in 1:p, j in 1:n]
    Yc = [rand(rng, Poisson(exp(η[i, j]))) for i in 1:p, j in 1:n]
    Yt = [η[i, j] + rand(rng, TDist(6)) for i in 1:p, j in 1:n]
    Nbb = fill(4, p, n)
    Ybb = [rand(rng, Binomial(4, 1 / (1 + exp(-η[i, j])))) for i in 1:p, j in 1:n]
    Yob = [rand(rng) < 0.2 ? 0.0 : (rand(rng) < 0.2 ? 1.0 : clamp(rand(rng, Beta(2, 2)), 1e-3, 1 - 1e-3))
           for i in 1:p, j in 1:n]
    Ybh = [rand(rng) < 0.3 ? 0.0 : clamp(rand(rng, Beta(2, 2)), 1e-3, 1 - 1e-3) for i in 1:p, j in 1:n]
    Ytw = [rand(rng) < 0.25 ? 0.0 : rand(rng, Gamma(2.0, exp(η[i, j]) / 2)) for i in 1:p, j in 1:n]
    Ym = vcat(Yc[1:2, :], Ybe[1:2, :])
    fams = [Poisson(), Poisson(), Beta(), Beta()]

    @testset "n_init = 1 matches the default fit" begin
        pairs = [
            (fit_truncated_poisson_gllvm(Ytp; K = K, kw...),
             fit_truncated_poisson_gllvm(Ytp; K = K, n_init = 1, kw...)),
            (fit_binomial_gllvm(Yb; K = K, kw...),
             fit_binomial_gllvm(Yb; K = K, n_init = 1, kw...)),
            (fit_ordinal_gllvm(Yo; K = K, kw...),
             fit_ordinal_gllvm(Yo; K = K, n_init = 1, kw...)),
            (fit_ordinal_gllvm_pertrait(Yo; K = K, kw...),
             fit_ordinal_gllvm_pertrait(Yo; K = K, n_init = 1, kw...)),
            (fit_censored_poisson_gllvm(Ytp; K = K, censored = falses(p, n), kw...),
             fit_censored_poisson_gllvm(Ytp; K = K, censored = falses(p, n), n_init = 1, kw...)),
            (fit_truncated_nbinom2_gllvm(Ytp; K = K, kw...),
             fit_truncated_nbinom2_gllvm(Ytp; K = K, n_init = 1, kw...)),
            (fit_zip_gllvm(Yz; K = K, hessian = :fisher, kw...),
             fit_zip_gllvm(Yz; K = K, hessian = :fisher, n_init = 1, kw...)),
            (fit_zinb_gllvm(Yz; K = K, hessian = :fisher, kw...),
             fit_zinb_gllvm(Yz; K = K, hessian = :fisher, n_init = 1, kw...)),
            (fit_zib_gllvm(Ybb; K = K, N = 4, kw...),
             fit_zib_gllvm(Ybb; K = K, N = 4, n_init = 1, kw...)),
            (fit_hurdle_poisson_gllvm(Yz; K = K, kw...),
             fit_hurdle_poisson_gllvm(Yz; K = K, n_init = 1, kw...)),
            (fit_hurdle_nb_gllvm(Yz; K = K, kw...),
             fit_hurdle_nb_gllvm(Yz; K = K, n_init = 1, kw...)),
            (fit_delta_lognormal_gllvm(Yd; K = K, kw...),
             fit_delta_lognormal_gllvm(Yd; K = K, n_init = 1, kw...)),
            (fit_delta_gamma_gllvm(Yd; K = K, kw...),
             fit_delta_gamma_gllvm(Yd; K = K, n_init = 1, kw...)),
            (fit_beta_hurdle_gllvm(Ybh; K = K, kw...),
             fit_beta_hurdle_gllvm(Ybh; K = K, n_init = 1, kw...)),
            (fit_beta_gllvm(Ybe; K = K, kw...),
             fit_beta_gllvm(Ybe; K = K, n_init = 1, kw...)),
            (fit_gamma_gllvm(Yg; K = K, kw...),
             fit_gamma_gllvm(Yg; K = K, n_init = 1, kw...)),
            (fit_exponential_gllvm(Yg; K = K, kw...),
             fit_exponential_gllvm(Yg; K = K, n_init = 1, kw...)),
            (fit_nb1_gllvm(Yc; K = K, kw...),
             fit_nb1_gllvm(Yc; K = K, n_init = 1, kw...)),
            (fit_tweedie_gllvm(Ytw; K = K, kw...),
             fit_tweedie_gllvm(Ytw; K = K, n_init = 1, kw...)),
            (fit_gp1_gllvm(Yc; K = K, kw...),
             fit_gp1_gllvm(Yc; K = K, n_init = 1, kw...)),
            (fit_compoisson_gllvm(Yc; K = K, kw...),
             fit_compoisson_gllvm(Yc; K = K, n_init = 1, kw...)),
            (fit_studentt_gllvm(Yt; K = K, nu = 6.0, kw...),
             fit_studentt_gllvm(Yt; K = K, nu = 6.0, n_init = 1, kw...)),
            (fit_beta_binomial_gllvm(Ybb; K = K, N = Nbb, kw...),
             fit_beta_binomial_gllvm(Ybb; K = K, N = Nbb, n_init = 1, kw...)),
            (fit_ordered_beta_gllvm(Yob; K = K, kw...),
             fit_ordered_beta_gllvm(Yob; K = K, n_init = 1, kw...)),
            (fit_mixed_gllvm(Ym; families = fams, K = K, kw...),
             fit_mixed_gllvm(Ym; families = fams, K = K, n_init = 1, kw...)),
        ]
        for (a, b) in pairs
            @test _ninit2173_same(a, b)
        end
        @test fit_gllvm(Yb; family = Binomial(), K = K, n_init = 1, kw...).loglik ==
              fit_binomial_gllvm(Yb; K = K, kw...).loglik
        @test fit_gllvm(Yz; family = ZIPoisson(), K = K, hessian = :fisher, n_init = 1, kw...).loglik ==
              fit_zip_gllvm(Yz; K = K, hessian = :fisher, kw...).loglik
        @test fit_gllvm(Ym; family = fams, K = K, n_init = 1, kw...).loglik ==
              fit_mixed_gllvm(Ym; families = fams, K = K, kw...).loglik
    end

    @testset "n_init = 2 is not worse than the default start" begin
        @test _ninit2173_not_worse(
            fit_truncated_poisson_gllvm(Ytp; K = K, n_init = 2, kw...),
            fit_truncated_poisson_gllvm(Ytp; K = K, kw...))
        @test _ninit2173_not_worse(
            fit_zip_gllvm(Yz; K = K, hessian = :fisher, n_init = 2, kw...),
            fit_zip_gllvm(Yz; K = K, hessian = :fisher, kw...))
        @test _ninit2173_not_worse(
            fit_binomial_gllvm(Yb; K = K, n_init = 2, kw...),
            fit_binomial_gllvm(Yb; K = K, kw...))
        @test _ninit2173_not_worse(
            fit_gamma_gllvm(Yg; K = K, n_init = 2, kw...),
            fit_gamma_gllvm(Yg; K = K, kw...))
    end

    @testset "bad requests and RNG" begin
        @test_throws ArgumentError fit_truncated_poisson_gllvm(Ytp; K = K, n_init = 0)
        @test_throws ArgumentError fit_binomial_gllvm(Yb; K = K, n_init = -1)
        @test_throws ArgumentError fit_zip_gllvm(Yz; K = K, n_init = 0)
        @test_throws ArgumentError fit_mixed_gllvm(Ym; families = fams, K = K, n_init = 0)
        @test_throws ArgumentError fit_binomial_gllvm(Yb; K = K, n_init = 2, aghq = 5)
        @test_throws ArgumentError fit_gllvm(Yo; family = Ordinal(), K = K, n_init = 2, aghq = 5)
        Random.seed!(9)
        expected = rand()
        Random.seed!(9)
        fit_truncated_poisson_gllvm(Ytp; K = K, n_init = 2, iterations = 15)
        @test rand() == expected
    end

    @testset "one start stops low and n_init leaves it" begin
        # Shared ordinal: the default start is the low start.
        rng, η, p, n, K = _ninit2173_design(5; p = 4, n = 20, scale = 0.7, shift = 0.2)
        Yo = [clamp(round(Int, 2 + η[i, j]), 1, 4) for i in 1:p, j in 1:n]
        low = fit_ordinal_gllvm(Yo; K = K, iterations = 50)
        rec = fit_ordinal_gllvm(Yo; K = K, n_init = 3, iterations = 50)
        @test rec.loglik > low.loglik + 1

        low = fit_ordinal_gllvm_pertrait(Yo; K = K, Λ_init = _ninit2173_seedL(p, K, 4), iterations = 50)
        rec = fit_ordinal_gllvm_pertrait(Yo; K = K, Λ_init = _ninit2173_seedL(p, K, 4), n_init = 5, iterations = 50)
        @test rec.loglik > low.loglik + 0.5

        rng, η, p, n, K = _ninit2173_design(5; p = 4, n = 20, scale = 0.7, shift = 0.2)
        Ytp = [max(1, rand(rng, NegativeBinomial(0.6, 0.6 / (0.6 + exp(η[i, j]))))) for i in 1:p, j in 1:n]
        low = fit_truncated_poisson_gllvm(Ytp; K = K, Λ_init = _ninit2173_seedL(p, K, 3), iterations = 60)
        rec = fit_truncated_poisson_gllvm(Ytp; K = K, Λ_init = _ninit2173_seedL(p, K, 3), n_init = 3, iterations = 60)
        @test rec.loglik > low.loglik + 0.5

        rng, η, p, n, K = _ninit2173_design(5)
        Yb = [rand(rng, Bernoulli(1 / (1 + exp(-η[i, j])))) for i in 1:p, j in 1:n]
        low = fit_binomial_gllvm(Yb; K = K, Λ_init = _ninit2173_seedL(p, K, 3), iterations = 30)
        rec = fit_binomial_gllvm(Yb; K = K, Λ_init = _ninit2173_seedL(p, K, 3), n_init = 6, iterations = 30)
        @test rec.loglik > low.loglik + 1

        rng, η, p, n, K = _ninit2173_design(8; p = 5, n = 22, scale = 1.1)
        Nbb = fill(5, p, n)
        Ybb = [rand(rng, Binomial(5, 1 / (1 + exp(-η[i, j])))) for i in 1:p, j in 1:n]
        low = fit_beta_binomial_gllvm(Ybb; K = K, N = Nbb, Λ_init = _ninit2173_seedL(p, K, 3), iterations = 8)
        rec = fit_beta_binomial_gllvm(Ybb; K = K, N = Nbb, Λ_init = _ninit2173_seedL(p, K, 3), n_init = 6, iterations = 8)
        @test rec.loglik > low.loglik + 1

        rng = Xoshiro(15)
        p, n, K = 4, 24, 2
        Λ = 0.9 .* randn(rng, p, K); z = randn(rng, K, n); η = 0.2 .+ Λ * z
        Ym = vcat([rand(rng, Poisson(exp(η[i, j]))) for i in 1:2, j in 1:n],
                  [rand(rng, Bernoulli(1 / (1 + exp(-η[i, j])))) for i in 1:2, j in 1:n])
        fams = [Poisson(), Poisson(), Binomial(), Binomial()]
        low = fit_mixed_gllvm(Ym; families = fams, K = K, Λ_init = _ninit2173_seedL(p, K, 6), iterations = 40)
        rec = fit_mixed_gllvm(Ym; families = fams, K = K, Λ_init = _ninit2173_seedL(p, K, 6), n_init = 7, iterations = 40)
        @test rec.loglik > low.loglik + 0.2

        rng = Xoshiro(2)
        p, n, K = 5, 24, 2
        Λ = 0.8 .* randn(rng, p, K); z = randn(rng, K, n); η = 0.2 .+ Λ * z
        Ytn = [max(1, rand(rng, Poisson(exp(η[i, j])))) for i in 1:p, j in 1:n]
        low = fit_truncated_nbinom2_gllvm(Ytn; K = K, Λ_init = _ninit2173_seedL(p, K, 6), iterations = 40)
        rec = fit_truncated_nbinom2_gllvm(Ytn; K = K, Λ_init = _ninit2173_seedL(p, K, 6), n_init = 6, iterations = 40)
        @test rec.loglik > low.loglik + 1

        rng, η, p, n, K = _ninit2173_design(2)
        Yc = [rand(rng, Poisson(exp(η[i, j]))) for i in 1:p, j in 1:n]
        low = fit_censored_poisson_gllvm(Yc; K = K, censored = falses(p, n),
                                         Λ_init = _ninit2173_seedL(p, K, 5), iterations = 25)
        rec = fit_censored_poisson_gllvm(Yc; K = K, censored = falses(p, n),
                                         Λ_init = _ninit2173_seedL(p, K, 5), n_init = 5, iterations = 25)
        @test rec.loglik > low.loglik + 1

        low = fit_gp1_gllvm(Yc; K = K, Λ_init = _ninit2173_seedL(p, K, 5), iterations = 25)
        rec = fit_gp1_gllvm(Yc; K = K, Λ_init = _ninit2173_seedL(p, K, 5), n_init = 5, iterations = 25)
        @test rec.loglik > low.loglik + 0.5

        rng, η, p, n, K = _ninit2173_design(2)
        Yn1 = [rand(rng, NegativeBinomial(1.2, 1.2 / (1.2 + exp(η[i, j])))) for i in 1:p, j in 1:n]
        low = fit_nb1_gllvm(Yn1; K = K, Λ_init = _ninit2173_seedL(p, K, 4), iterations = 25)
        rec = fit_nb1_gllvm(Yn1; K = K, Λ_init = _ninit2173_seedL(p, K, 4), n_init = 5, iterations = 25)
        @test rec.loglik > low.loglik + 1

        rng, η, p, n, K = _ninit2173_design(4)
        Yg = [rand(rng, Gamma(2.0, exp(η[i, j]) / 2)) for i in 1:p, j in 1:n]
        low = fit_gamma_gllvm(Yg; K = K, Λ_init = _ninit2173_seedL(p, K, 5), iterations = 25)
        rec = fit_gamma_gllvm(Yg; K = K, Λ_init = _ninit2173_seedL(p, K, 5), n_init = 5, iterations = 25)
        @test rec.loglik > low.loglik + 0.2

        rng, η, p, n, K = _ninit2173_design(2)
        Ye = [rand(rng, Exponential(exp(-η[i, j]))) for i in 1:p, j in 1:n]
        low = fit_exponential_gllvm(Ye; K = K, Λ_init = _ninit2173_seedL(p, K, 5), iterations = 25)
        rec = fit_exponential_gllvm(Ye; K = K, Λ_init = _ninit2173_seedL(p, K, 5), n_init = 5, iterations = 25)
        @test rec.loglik > low.loglik + 1

        rng, η, p, n, K = _ninit2173_design(3)
        Yt = [η[i, j] + rand(rng, TDist(5)) for i in 1:p, j in 1:n]
        low = fit_studentt_gllvm(Yt; K = K, nu = 5.0, Λ_init = _ninit2173_seedL(p, K, 5), iterations = 25)
        rec = fit_studentt_gllvm(Yt; K = K, nu = 5.0, Λ_init = _ninit2173_seedL(p, K, 5), n_init = 5, iterations = 25)
        @test rec.loglik > low.loglik + 0.1

        rng, η, p, n, K = _ninit2173_design(9; p = 5, n = 22, scale = 1.2, shift = 0.15)
        Ybe = [clamp(rand(rng, Beta(2 / (1 + exp(-η[i, j])), 2 / (1 + exp(η[i, j])))), 1e-3, 1 - 1e-3)
               for i in 1:p, j in 1:n]
        low = fit_beta_gllvm(Ybe; K = K, Λ_init = _ninit2173_tri(p, K, 3.0), iterations = 20)
        rec = fit_beta_gllvm(Ybe; K = K, Λ_init = _ninit2173_tri(p, K, 3.0), n_init = 6, iterations = 20)
        @test rec.loglik > low.loglik + 0.5

        rng, η, p, n, K = _ninit2173_design(6; p = 5, n = 22, scale = 1.2, shift = 0.15)
        # The pinned ordered-beta cell draws a Beta matrix first, then these responses.
        _ = [clamp(rand(rng, Beta(2 / (1 + exp(-η[i, j])), 2 / (1 + exp(η[i, j])))), 1e-3, 1 - 1e-3)
             for i in 1:p, j in 1:n]
        Yob = [rand(rng) < 0.3 ? 0.0 :
               (rand(rng) < 0.3 ? 1.0 : clamp(0.5 + 0.15 * η[i, j] + 0.2 * randn(rng), 1e-3, 1 - 1e-3))
               for i in 1:p, j in 1:n]
        low = fit_ordered_beta_gllvm(Yob; K = K, Λ_init = zeros(p, K), iterations = 20)
        rec = fit_ordered_beta_gllvm(Yob; K = K, Λ_init = zeros(p, K), n_init = 6, iterations = 20)
        @test rec.loglik > low.loglik + 1

        rng, η, p, n, K = _ninit2173_design(9; p = 5, n = 22, scale = 1.2, shift = 0.15)
        Ytw = [rand(rng) < 0.4 ? 0.0 : rand(rng, Gamma(1.2, exp(η[i, j]) / 1.2)) for i in 1:p, j in 1:n]
        low = fit_tweedie_gllvm(Ytw; K = K, Λ_init = zeros(p, K), iterations = 20)
        rec = fit_tweedie_gllvm(Ytw; K = K, Λ_init = zeros(p, K), n_init = 6, iterations = 20)
        @test rec.loglik > low.loglik + 1

        rng, η, p, n, K = _ninit2173_design(2; p = 5, n = 16, scale = 1.0, shift = 0.15)
        Ycp = [rand(rng, Poisson(max(exp(η[i, j]), 0.2))) for i in 1:p, j in 1:n]
        low = fit_compoisson_gllvm(Ycp; K = K, Λ_init = _ninit2173_seedL(p, K, 7), iterations = 12)
        rec = fit_compoisson_gllvm(Ycp; K = K, Λ_init = _ninit2173_seedL(p, K, 7), n_init = 6, iterations = 12)
        @test rec.loglik > low.loglik + 1
    end

    @testset "two-part starts without a public loading keyword" begin
        # These fitters have no public Λ_init. The low start is passed through the
        # internal loading keyword, and the shared helper is the public n_init path.
        function _ninit2173_twocell(seed)
            rng = Xoshiro(seed)
            p, n, K = 4, 18, 2
            Λ = 0.9 .* randn(rng, p, K)
            z = randn(rng, K, n)
            η = 0.25 .+ Λ * z
            Yz = [rand(rng) < 0.35 ? 0 : rand(rng, Poisson(exp(η[i, j]))) for i in 1:p, j in 1:n]
            Yd = [rand(rng) < 0.35 ? 0.0 : exp(η[i, j] + 0.25 * randn(rng)) for i in 1:p, j in 1:n]
            Ybh = [rand(rng) < 0.35 ? 0.0 : clamp(rand(rng, Beta(2, 2)), 1e-3, 1 - 1e-3) for i in 1:p, j in 1:n]
            Ybb = [rand(rng, Binomial(4, 1 / (1 + exp(-η[i, j])))) for i in 1:p, j in 1:n]
            return Yz, Yd, Ybh, Ybb, p, K
        end
        kw = (iterations = 25,)
        Yz, Yd, Ybh, Ybb, p, K = _ninit2173_twocell(2)

        low = GLLVModels._fit_zip_gllvm_start(Yz; K = K, hessian = :fisher,
                                              _Λ_init = _ninit2173_seedL(p, K, 6), kw...)
        rec = GLLVModels._best_of_starts(GLLVModels._fit_zip_gllvm_start, Yz, K, 6,
                (; hessian = :fisher, kw..., _Λ_init = _ninit2173_seedL(p, K, 6)); startkw = :_Λ_init)
        @test rec.loglik > low.loglik + 0.5

        Z = zeros(p, K)
        low = GLLVModels._fit_zinb_gllvm_start(Yz; K = K, hessian = :fisher, _Λ_init = Z, kw...)
        rec = GLLVModels._best_of_starts(GLLVModels._fit_zinb_gllvm_start, Yz, K, 6,
                (; hessian = :fisher, kw..., _Λ_init = Z); startkw = :_Λ_init)
        @test rec.loglik > low.loglik + 0.5

        low = GLLVModels._fit_hurdle_poisson_gllvm_start(Yz; K = K, _Λ_init = _ninit2173_seedL(p, K, 5), kw...)
        rec = GLLVModels._best_of_starts(GLLVModels._fit_hurdle_poisson_gllvm_start, Yz, K, 6,
                (; kw..., _Λ_init = _ninit2173_seedL(p, K, 5)); startkw = :_Λ_init)
        @test rec.loglik > low.loglik + 1

        low = GLLVModels._fit_hurdle_nb_gllvm_start(Yz; K = K, _Λ_init = _ninit2173_seedL(p, K, 5), kw...)
        rec = GLLVModels._best_of_starts(GLLVModels._fit_hurdle_nb_gllvm_start, Yz, K, 6,
                (; kw..., _Λ_init = _ninit2173_seedL(p, K, 5)); startkw = :_Λ_init)
        @test rec.loglik > low.loglik + 0.5

        low = GLLVModels._fit_delta_lognormal_gllvm_start(Yd; K = K, _Λ_init = _ninit2173_seedL(p, K, 5), kw...)
        rec = GLLVModels._best_of_starts(GLLVModels._fit_delta_lognormal_gllvm_start, Yd, K, 6,
                (; kw..., _Λ_init = _ninit2173_seedL(p, K, 5)); startkw = :_Λ_init)
        @test rec.loglik > low.loglik + 0.15

        low = GLLVModels._fit_delta_gamma_gllvm_start(Yd; K = K, _Λ_init = _ninit2173_seedL(p, K, 2), kw...)
        rec = GLLVModels._best_of_starts(GLLVModels._fit_delta_gamma_gllvm_start, Yd, K, 6,
                (; kw..., _Λ_init = _ninit2173_seedL(p, K, 2)); startkw = :_Λ_init)
        @test rec.loglik > low.loglik + 0.5

        zstart = (Y; K, _Λ_init = nothing, kw...) ->
            GLLVModels._fit_zib_gllvm_start(Y; K = K, N = 4, _Λ_init = _Λ_init, kw...)
        low = zstart(Ybb; K = K, _Λ_init = Z, kw...)
        rec = GLLVModels._best_of_starts(zstart, Ybb, K, 6, (; kw..., _Λ_init = Z); startkw = :_Λ_init)
        @test rec.loglik > low.loglik + 1

        _, _, Ybh11, _, p, K = _ninit2173_twocell(11)
        low = GLLVModels._fit_beta_hurdle_gllvm_start(Ybh11; K = K, _Λ_init = _ninit2173_seedL(p, K, 7), kw...)
        rec = GLLVModels._best_of_starts(GLLVModels._fit_beta_hurdle_gllvm_start, Ybh11, K, 6,
                (; kw..., _Λ_init = _ninit2173_seedL(p, K, 7)); startkw = :_Λ_init)
        @test rec.loglik > low.loglik + 0.1

        @test fit_zip_gllvm(Yz; K = K, hessian = :fisher, n_init = 1, kw...).loglik ==
              fit_zip_gllvm(Yz; K = K, hessian = :fisher, kw...).loglik
    end
end
