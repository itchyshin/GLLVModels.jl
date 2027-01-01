# refs #1193 (D-388, item 12): the `loglik` of a variational fit is the ELBO, a lower bound. The
# display says so and `aic` / `bic` warn; no value changes, and Laplace fits stay as they were.
using GLLVModels, Test, Random, Distributions
using GLLVModels: loglikelihood, dof, nobs

_va_logs(f) = first(Test.collect_test_logs(f; min_level = Base.CoreLogging.Warn))
_va_warned(f) = count(l -> occursin("lower bound (ELBO)", string(l.message)), _va_logs(f))

function _va_cases()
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

@testset "variational fits are labelled as a lower bound: $va" for (va, laplace, Y, kw) in _va_cases()
    f = va(Y; K = 1, iterations = 60, kw...)
    @test f.variational
    @test loglikelihood(f) == f.loglik

    # Showing a fit labels the value and does not warn.
    text = sprint(show, MIME("text/plain"), f)
    @test occursin("ELBO", text)
    @test !occursin("logLik =", text)
    @test occursin("ELBO", sprint(show, f))
    # `summary` of these two types is the bare type name, with no value to label.
    @test f isa Union{ExponentialFit, DeltaGammaFit} || occursin("ELBO", summary(f))
    @test _va_warned(() -> (sprint(show, MIME("text/plain"), f); sprint(show, f); summary(f))) == 0

    # The values are the plain formulas; the warning comes once per fit.
    @test _va_warned(() -> (@test aic(f) == 2 * dof(f) - 2 * f.loglik; bic(f, 100); aic(f))) == 1
    # A second fit is a new object, and either form of bic is enough to warn.
    g = va(Y; K = 1, iterations = 60, kw...)
    @test _va_warned(() -> (@test bic(g, 100) == dof(g) * log(100) - 2 * g.loglik)) == 1
    h = va(Y; K = 1, iterations = 60, kw...)
    @test _va_warned(() -> (@test bic(h, Y) == bic(h, length(Y)))) == 1

    # The method for missing cells marks its fit too.
    Ym = Matrix{Union{Missing, eltype(Y)}}(Y)
    Ym[2, 3] = missing
    @test va(Ym; K = 1, iterations = 60, kw...).variational

    # The Laplace fitter returns the same type, with no label and no warning.
    l = laplace(Y; K = 1, iterations = 60, kw...)
    @test typeof(l).name === typeof(f).name
    @test !l.variational
    @test !occursin("ELBO", sprint(show, MIME("text/plain"), l) * sprint(show, l) * summary(l))
    @test _va_warned(() -> (aic(l); bic(l, 100); bic(l, Y))) == 0
end
