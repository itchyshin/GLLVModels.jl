# refs #1193: the `loglik` of a variational fit is the ELBO, a lower bound, and a variational and a
# Laplace fit share one type. Likelihood-ratio and information-criterion comparisons of two fits
# refuse a variational fit; comparisons of Laplace fits are unchanged.
using GLLVModels, Test, Random, Distributions

function _va_refusal(f)
    try
        f()
    catch e
        e isa ArgumentError || rethrow()
        return e.msg
    end
    return ""   # no refusal
end

function _va_comparison_cases()
    rng = MersenneTwister(1193)
    p, n = 4, 40
    counts = [rand(rng, Poisson(3.0)) for _ in 1:p, _ in 1:n]
    positive = [rand(rng, Gamma(2.0, 1.5)) for _ in 1:p, _ in 1:n]
    props = [rand(rng, Beta(2.0, 3.0)) for _ in 1:p, _ in 1:n]
    hurdle = [rand(rng) < 0.3 ? 0.0 : positive[t, s] for t in 1:p, s in 1:n]
    trials = fill(6, p, n)
    successes = [rand(rng, Binomial(6, 0.4)) for _ in 1:p, _ in 1:n]
    return (
        (fit_poisson_gllvm_va, fit_poisson_gllvm, counts, (;)),
        (fit_nb_gllvm_va, fit_nb_gllvm, counts, (;)),
        (fit_binomial_gllvm_va, fit_binomial_gllvm, successes, (; N = trials)),
        (fit_beta_gllvm_va, fit_beta_gllvm, props, (;)),
        (fit_gamma_gllvm_va, fit_gamma_gllvm, positive, (;)),
        (fit_exponential_gllvm_va, fit_exponential_gllvm, positive, (;)),
        (fit_delta_gamma_gllvm_va, fit_delta_gamma_gllvm, hurdle, (;)),
    )
end

@testset "comparisons refuse variational fits: $va" for (va, laplace, Y, kw) in _va_comparison_cases()
    v1 = va(Y; K = 1, iterations = 60, kw...)
    v2 = va(Y; K = 2, iterations = 60, kw...)
    l1 = laplace(Y; K = 1, iterations = 60, kw...)
    l2 = laplace(Y; K = 2, iterations = 60, kw...)

    # Two variational fits, and either mix with a Laplace fit, in either argument order.
    for fits in ((v1, v2), (v1, l2), (l1, v2), (v2, l1)), test in (:chibar, :chisq, :none)
        msg = _va_refusal(() -> gllvm_anova(fits...; test = test))
        @test occursin("variational", msg) && occursin("ELBO", msg)
    end
    # The message says which arguments are variational.
    @test occursin("argument(s) 2 ", _va_refusal(() -> gllvm_anova(l1, v2)))

    for cmp in (GLLVModels.compare_fits_dep_vs_two_psi, GLLVModels.compare_fits_indep_vs_two_psi),
            fits in ((v1, v2), (v1, l2), (l1, v2))
        msg = _va_refusal(() -> cmp(fits..., size(Y, 2)))
        @test occursin("variational", msg) && occursin("compare_fits_Sigma_table", msg)
    end

    # Laplace fits compare as before, and the covariance comparison stays open to any fit.
    @test gllvm_anova(l1, l2).loglik == [l1.loglik, l2.loglik]
    @test GLLVModels.compare_fits_dep_vs_two_psi(l1, l2, size(Y, 2)).loglik_alt == l2.loglik
    @test GLLVModels.compare_fits_Sigma_table(v1, l2).frobenius_norm >= 0
end
