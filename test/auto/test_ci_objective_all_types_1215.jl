# `confint` / `vcov` / `stderror` rebuild the objective from the supplied data. The check that the
# rebuilt objective reproduces `fit.loglik` (relative 1e-6) used to run only for the offset fit
# types, so a `Y`, `X` or `N` of the right size that is not the fit's returned the standard errors
# of another model (finite or NaN) with no message. It now runs for every fit type except `NBGroupedCovFit` (left unchecked, Q-DB-3).
using Test
using GLLVModels
using Random
using Distributions: Poisson, Binomial, NegativeBinomial
const GM1215 = GLLVModels

@testset "rebuilt objective must reproduce fit.loglik, every fit type but NBGroupedCovFit (#1215)" begin
    rng = MersenneTwister(1215)
    p, n, K = 5, 60, 1
    z = randn(rng, n); lam = [0.8, 0.5, -0.6, 0.7, 0.4]; b = [0.5, 0.2, 0.8, 0.3, 0.6]
    η = [b[t] + lam[t] * z[s] for t in 1:p, s in 1:n]
    X3 = randn(rng, p, n, 1)
    ηx = η .+ 0.3 .* X3[:, :, 1]
    Yp = Float64.([rand(rng, Poisson(exp(0.5 * ηx[t, s] + 0.8))) for t in 1:p, s in 1:n])
    Nb = fill(8, p, n)
    Yb = [rand(rng, Binomial(8, 1 / (1 + exp(-ηx[t, s])))) for t in 1:p, s in 1:n]
    Yu = clamp.(1 ./ (1 .+ exp.(-η)) .+ 0.1 .* randn(rng, p, n), 0.02, 0.98)
    Yu[1, 1:6] .= 0.0; Yu[2, 1:6] .= 1.0
    Yh = copy(Yu); Yh[rand(rng, p, n) .< 0.25] .= 0.0; Yh[Yh .== 1.0] .= 0.97
    Yzi = copy(Yp); Yzi[rand(rng, p, n) .< 0.25] .= 0.0
    Yo = [clamp(round(Int, 2 + η[t, s] + 0.5randn(rng)), 1, 4) for t in 1:p, s in 1:n]
    Yst = η .+ 0.5 .* randn(rng, p, n)
    Yln = exp.(0.5 .* η .+ 0.3 .* randn(rng, p, n))
    Ymn = reshape(rand(rng, 1:3, n), 1, n); Xm = randn(rng, n, 2)
    grp = [1, 1, 2, 2, 3]
    Nwrong = fill(16, p, n)
    Xwrong = 2 .* X3

    # (name, fit, Y, kwargs of the right call, [(label, Ybad, kwargs of the wrong call)])
    cases = Any[
        ("GllvmCovFit", fit_gllvm_cov(Yb; family = Binomial(), X = X3, K = K, N = Nb), Yb, (X = X3, N = Nb),
         [("N = 16", Yb, (X = X3, N = Nwrong)), ("N omitted", Yb, (X = X3,)), ("2X", Yb, (X = Xwrong, N = Nb))]),
        ("RowRandomFit", fit_row_random_gllvm(Yb; family = Binomial(), K = K, N = Nb), Yb, (N = Nb,),
         [("N = 16", Yb, (N = Nwrong,))]),
        ("QuadraticFit", fit_quadratic_gllvm(Yp; family = Poisson(), K = K), Yp, (;),
         [("Y + 1", Yp .+ 1, (;)), ("3Y", 3 .* Yp, (;))]),
        ("RowEffectFit", fit_roweffect_gllvm(Yp; family = Poisson(), K = K), Yp, (;),
         [("3Y", 3 .* Yp, (;))]),
        ("ZIPCovFit", fit_zip_gllvm_cov(Yzi; X = X3, K = K), Yzi, (X = X3,),
         [("3Y", 3 .* Yzi, (X = X3,)), ("2X", Yzi, (X = Xwrong,))]),
        ("OrdinalFit", fit_ordinal_gllvm(Yo; K = K), Yo, (;),
         [("reversed Y", 5 .- Yo, (;))]),
        ("OrdinalPerTraitCovFit", fit_ordinal_gllvm_pertrait_cov(Yo; X = X3, K = K), Yo, (X = X3,),
         [("2X", Yo, (X = Xwrong,))]),
        ("TweedieFit", fit_tweedie_gllvm(Yzi; K = K), Yzi, (;),
         [("3Y", 3 .* Yzi, (;))]),
        ("BetaHurdleFit", fit_beta_hurdle_gllvm(Yh; K = K), Yh, (;),
         [("Y^2", Yh .^ 2, (;))]),
        ("OrderedBetaFit", fit_ordered_beta_gllvm(Yu; K = K), Yu, (;),
         [("Y^2", Yu .^ 2, (;))]),
        ("StudentTFit", fit_studentt_gllvm(Yst; K = K, nu = 5.0), Yst, (;),
         [("3Y", 3 .* Yst, (;))]),
        ("MultinomialFit", fit_multinomial_gllvm(Ymn; X = Xm), Ymn, (X = Xm,),
         [("4 - Y", 4 .- Ymn, (X = Xm,))]),
        ("LognormalFit", fit_lognormal_gllvm(Yln; K = K), Yln, (;),
         [("3Y", 3 .* Yln, (;))]),
        ("BetaBinomialFit", fit_beta_binomial_gllvm(Yb; K = K, N = Nb), Yb, (N = Nb,),
         [("N = 16", Yb, (N = Nwrong,))]),
        ("BetaBinomialGroupedFit", fit_beta_binomial_gllvm_grouped(Yb; K = K, N = Nb, group = grp), Yb, (N = Nb,),
         [("N = 16", Yb, (N = Nwrong,))]),
        ("BetaBinomialGroupedCovFit",
         fit_beta_binomial_gllvm_grouped_cov(Yb; X = X3, K = K, N = Nb, group = grp), Yb, (X = X3, N = Nb),
         [("N = 16", Yb, (X = X3, N = Nwrong))]),
    ]

    for (name, fit, Y, kw, wrongs) in cases
        @testset "$name" begin
            @test string(nameof(typeof(fit))) == name
            # the fit's own data: same Wald table as the adapter alone (the check changes nothing)
            ci = confint(fit, Y; method = :wald, kw...)
            ad = GM1215._family_ci(fit, Y; kw...)
            ref = GM1215._family_wald(ad, GM1215._family_select(nothing, ad.names), 0.95)
            @test isequal(ci.estimate, ref.estimate) && isequal(ci.se, ref.se)
            @test any(isfinite, ci.se)
            @test size(vcov(fit, Y; kw...), 1) == length(ci.term)
            for (label, Yw, kww) in wrongs
                @testset "$label" begin
                    @test_throws ArgumentError confint(fit, Yw; method = :wald, kww...)
                    @test_throws ArgumentError vcov(fit, Yw; kww...)
                    # `stderror(fit, Y)` has no method for some fit types (QuadraticFit, OrderedBetaFit)
                    hasmethod(stderror, Tuple{typeof(fit), typeof(Yw)}) &&
                        @test_throws ArgumentError stderror(fit, Yw; kww...)
                end
            end
            err = try confint(fit, wrongs[1][2]; method = :wald, wrongs[1][3]...); nothing catch e; e end
            @test err isa ArgumentError
            msg = err isa ArgumentError ? err.msg : ""
            # the message says what to check
            @test all(occursin(w, msg) for w in ("`Y`", "`X`", "`N`", "offset", "mask"))
        end
    end

    @testset "profile and bootstrap go through the same check" begin
        name, fit, Y, kw, wrongs = cases[3]
        _, Yw, kww = wrongs[1]
        @test_throws ArgumentError confint(fit, Yw; method = :profile, parm = "beta[1]", kww...)
        @test_throws ArgumentError confint(fit, Yw; method = :bootstrap, n_boot = 5, kww...)
        name, fit, Y, kw, wrongs = cases[2]
        _, Yw, kww = wrongs[1]
        @test_throws ArgumentError confint(fit, Yw; method = :profile, parm = "beta[1]", kww...)
        @test_throws ArgumentError confint(fit, Yw; method = :bootstrap, n_boot = 5, kww...)
    end

    @testset "a fit made with a mask, called without it, is refused" begin
        mk = trues(p, n); mk[:, 1:10] .= false
        fm = fit_beta_binomial_gllvm_grouped(Yb; K = K, N = Nb, group = grp, mask = mk)
        @test_throws ArgumentError confint(fm, Yb; N = Nb)
        @test all(isfinite, confint(fm, Yb; N = Nb, mask = mk).estimate)
    end
end
