# `confint` / `vcov` on a beta-binomial fit need the trial counts `N` again (the fit does not
# store them; the default is one trial per cell). On main nothing looked at `N` for these fit
# types, so omitting it on a fit made with N = 10, or passing a matrix of the wrong size,
# returned all-NaN standard errors and bounds with `pd_hessian = false` and no message (every
# y > 1 is outside Binomial(1, .)'s support, so the objective is the failure sentinel). Binomial
# fits were already refused in both cases. The beta-binomial types (shared, grouped, grouped
# with X) now throw an ArgumentError that names the trial counts.
#
# Not covered here (pending decision, DECISIONS.md of lane f8-01-1214): a wrong `N` of the right
# size that is still >= Y everywhere (20 for 10) returns finite standard errors of another model.
using Test
using GLLVModels
using Random
using Distributions: Binomial, Beta

@testset "confint on a beta-binomial fit refuses missing or wrong trial counts" begin
    rng = MersenneTwister(12)
    p, n, K, ntr = 4, 80, 1, 10
    lam = [0.8, 0.5, -0.6, 0.7]; b = [0.5, 0.2, 0.8, 0.3]
    x = randn(rng, n); X = reshape(repeat(x', p, 1), p, n, 1)
    Nm = fill(ntr, p, n); Y = zeros(Int, p, n)
    for s in 1:n
        z = randn(rng)
        for t in 1:p
            μ = inv(1 + exp(-(0.3 * b[t] + 0.3 * x[s] + lam[t] * z)))
            Y[t, s] = rand(rng, Binomial(ntr, clamp(rand(rng, Beta(μ * 5, (1 - μ) * 5)), 1e-9, 1 - 1e-9)))
        end
    end
    @test maximum(Y) > 1
    group = [1, 1, 2, 2]
    cases = (
        ("BetaBinomialFit", fit_beta_binomial_gllvm(Y; K = K, N = Nm), (;)),
        ("BetaBinomialGroupedFit", fit_beta_binomial_gllvm_grouped(Y; K = K, N = Nm, group = group), (;)),
        ("BetaBinomialGroupedCovFit",
         fit_beta_binomial_gllvm_grouped_cov(Y; X = X, K = K, N = Nm, group = group), (; X = X)),
    )
    for (name, fit, kw) in cases
        @testset "$name" begin
            @test string(nameof(typeof(fit))) == name
            # the right trial counts: intervals as before
            ci = confint(fit, Y; N = Nm, kw...)
            @test ci.method === :wald
            @test all(isfinite, ci.estimate)
            @test any(isfinite, ci.se)
            @test size(vcov(fit, Y; N = Nm, kw...)) == (length(ci.term), length(ci.term))
            # N omitted (main: all-NaN se, no message)
            @test_throws ArgumentError confint(fit, Y; kw...)
            @test_throws ArgumentError vcov(fit, Y; kw...)
            # N smaller than a response somewhere (main: all-NaN se, no message)
            @test_throws ArgumentError confint(fit, Y; N = fill(maximum(Y) - 1, p, n), kw...)
            # N of the wrong size (main: all-NaN se, no message)
            @test_throws ArgumentError confint(fit, Y; N = fill(ntr, p, n - 5), kw...)
            # the other methods share the setup
            @test_throws ArgumentError confint(fit, Y; method = :profile, parm = "beta[1]", kw...)
            @test_throws ArgumentError confint(fit, Y; method = :bootstrap, n_boot = 10, kw...)
            # the message names the trial counts
            err = try confint(fit, Y; kw...); nothing catch e; e end
            @test err isa ArgumentError && occursin("trial counts", err.msg)
        end
    end

    @testset "a masked cell may hold a count above its trials" begin
        mk = trues(p, n); mk[2, 5] = false; mk[4, 17] = false
        fm = fit_beta_binomial_gllvm_grouped(Y; K = K, N = Nm, group = group, mask = mk)
        Yhi = copy(Y); Yhi[2, 5] = 99; Yhi[4, 17] = 99
        ci = confint(fm, Y; N = Nm, mask = mk)
        @test all(isfinite, ci.estimate)
        @test isequal(confint(fm, Yhi; N = Nm, mask = mk), ci)
        # ... but not an observed one
        Ybad = copy(Y); Ybad[3, 7] = 99
        @test_throws ArgumentError confint(fm, Ybad; N = Nm, mask = mk)
    end

    @testset "a one-trial (Bernoulli) beta-binomial fit needs no N" begin
        Y1 = Int.(Y .> 5)
        f1 = fit_beta_binomial_gllvm(Y1; K = K)
        # With one trial per cell the precision is not identified, so the fit says
        # `converged = false` (refs #2016) and Wald intervals are refused (refs #1608),
        # whether `N` is omitted or given as ones.
        @test !f1.converged
        msg(; kw...) = try confint(f1, Y1; kw...); "" catch e; sprint(showerror, e) end
        @test occursin("did not converge", msg())
        @test msg(N = fill(1, p, n)) == msg()
        # :profile is not refused for that reason, and needs no N either
        pr = confint(f1, Y1; method = :profile, parm = "beta[1]")
        @test all(isfinite, pr.estimate)
        @test isequal(pr, confint(f1, Y1; method = :profile, parm = "beta[1]", N = fill(1, p, n)))
    end
end
