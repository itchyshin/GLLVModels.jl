# `confint_lv_effects` on a Gaussian or shared-cutpoint ordinal X_lv fit rebuilt the objective
# from the `Y` and `X_lv` it was handed and never checked that they are the fit's data (the
# Poisson / binomial / NB / Gamma / Beta method does). Another response, a response with its
# units in another order, or another `X_lv` returned finite intervals with
# `pd_hessian = true` and no message. All three are now ArgumentErrors, for every method.
using Test
using GLLVModels
using Random

_refused(f) = try
    f(); nothing
catch e
    e
end

@testset "confint_lv_effects (Gaussian, ordinal): Y and X_lv must be the fit's data" begin
    rng = MersenneTwister(5151)
    p, n, K = 5, 150, 1
    X_lv = reshape(randn(rng, n), n, 1)
    X_other = reshape(randn(rng, n), n, 1)
    lam = [0.6, -0.45, 0.4, 0.3, -0.25]
    z = 0.7 .* X_lv[:, 1] .+ randn(rng, n)
    perm = randperm(rng, n)

    @testset "Gaussian" begin
        Y = lam .* z' .+ 0.3 .* randn(rng, p, n)
        fit = fit_gaussian_gllvm(Y; K = K, X_lv = X_lv, iterations = 300)
        ok = confint_lv_effects(fit, Y, X_lv)
        @test ok.pd_hessian && all(isfinite, ok.se)
        @test all(isfinite, confint_lv_effects(fit, Y, X_lv; method = :wald_t_unit).se)
        cb = confint_lv_effects(fit, Y, X_lv; method = :bootstrap, n_boot = 12, seed = 2)
        @test cb.n_converged >= 10 && all(isfinite, cb.lower)
        wrong = (("another Y", Y .+ 1.5 .* randn(rng, p, n), X_lv),
                 ("units of Y in another order", Y[:, perm], X_lv),
                 ("another X_lv", Y, X_other),
                 ("Y with a trait missing", Y[1:(p - 1), :], X_lv))
        @testset "$lab" for (lab, Yw, Xw) in wrong
            e = _refused(() -> confint_lv_effects(fit, Yw, Xw))
            @test e isa ArgumentError
            e isa ArgumentError && @test occursin("data the fit was made with", e.msg)
            @test _refused(() -> confint_lv_effects(fit, Yw, Xw; method = :wald_t_unit)) isa ArgumentError
            @test _refused(() -> confint_lv_effects(fit, Yw, Xw; method = :profile, profile_indices = [1])) isa ArgumentError
            @test _refused(() -> confint_lv_effects(fit, Yw, Xw; method = :bootstrap, n_boot = 12)) isa ArgumentError
        end
    end

    @testset "ordinal" begin
        Y = [clamp(1 + floor(Int, 2 + lam[t] * z[s] + randn(rng)), 1, 4) for t in 1:p, s in 1:n]
        fit = fit_ordinal_gllvm(Y; K = K, X_lv = X_lv)
        ok = confint_lv_effects(fit, Y, X_lv)
        @test ok.pd_hessian && all(isfinite, ok.se)
        wrong = (("units of Y in another order", Y[:, perm], X_lv), ("another X_lv", Y, X_other))
        @testset "$lab" for (lab, Yw, Xw) in wrong
            e = _refused(() -> confint_lv_effects(fit, Yw, Xw))
            @test e isa ArgumentError
            e isa ArgumentError && @test occursin("data the fit was made with", e.msg)
            @test _refused(() -> confint_lv_effects(fit, Yw, Xw; method = :bootstrap, n_boot = 12)) isa ArgumentError
        end
        # A fit made with a mask or with missing cells is refused on its own data (the masked
        # call returned finite intervals of the all-cells objective): the message says why.
        msk = trues(p, n); msk[2, 3:20] .= false; msk[4, 50:70] .= false
        Ym = Matrix{Union{Missing, Int}}(Y); Ym[.!msk] .= missing
        for (fm, Yf) in ((fit_ordinal_gllvm(Y; K = K, X_lv = X_lv, mask = msk), Y),
                         (fit_ordinal_gllvm(Ym; K = K, X_lv = X_lv), Ym))
            e = _refused(() -> confint_lv_effects(fm, Yf, X_lv))
            @test e isa ArgumentError
            @test e isa ArgumentError && occursin("made with a mask or missing cells", e.msg)
        end
    end
end
