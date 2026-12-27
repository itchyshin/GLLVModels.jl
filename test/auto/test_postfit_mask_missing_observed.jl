using GLLVModels, Test, Distributions, StableRNGs

# Post-fit methods of a Laplace Poisson fit took an explicit `mask` that marks a `missing`
# cell of `Y` as observed and read that cell as a count of 0: the site's latent score,
# prediction and residuals were those of different data, with no message. The fitter
# refuses the same mask (#763). They now refuse it too, with the fitter's message.

@testset "post-fit: a mask cannot mark a missing cell observed (Poisson)" begin
    rng = StableRNG(20261214)
    p, n = 4, 30
    lam = [0.8, -0.6, 0.5, 0.7]
    z = randn(rng, n)
    Y = [rand(rng, Poisson(exp(1.5 + lam[t] * z[i]))) for t in 1:p, i in 1:n]
    fit = fit_poisson_gllvm(Y; K = 1)
    Ym = Matrix{Union{Missing,Int}}(Y)
    Ym[1, 1] = missing
    Ym[2, 1] = missing
    allobs = trues(p, n)
    derived = GLLVModels.observed_mask(Ym)

    function err_of(f)
        try
            f()
            return nothing
        catch e
            return e
        end
    end

    @testset "$name" for (name, f) in [
            "getLV"     => () -> getLV(fit, Ym; mask = allobs),
            "predict"   => () -> predict(fit, Ym; mask = allobs),
            "residuals" => () -> residuals(fit, Ym; mask = allobs, rng = StableRNG(1)),
            "confint"   => () -> confint(fit, Ym; mask = allobs)]
        e = err_of(f)
        @test e isa ArgumentError
        if e isa ArgumentError
            msg = sprint(showerror, e)
            @test occursin("`missing`", msg)
            @test occursin("(1, 1)", msg)
        end
    end

    # the fitter's rule, for reference
    @test_throws ArgumentError fit_poisson_gllvm(Ym; K = 1, mask = allobs)

    @testset "masks that respect the missing cells are unchanged" begin
        lv_none = getLV(fit, Ym)
        lv_der = getLV(fit, Ym; mask = derived)
        @test lv_none == lv_der
        @test all(isfinite, lv_der)
        # the placeholder is not read: site 1 differs from the count-of-0 answer
        Y0 = copy(Y); Y0[1, 1] = 0; Y0[2, 1] = 0
        @test abs(getLV(fit, Y0)[1, 1] - lv_der[1, 1]) > 1e-3
        # a mask that drops more cells than the missing ones is accepted
        more = copy(derived); more[3, 5] = false
        @test all(isfinite, getLV(fit, Ym; mask = more))
        # a fully observed Y with an all-true mask is the no-mask answer
        @test getLV(fit, Y; mask = allobs) == getLV(fit, Y)
        @test predict(fit, Ym; mask = derived) == predict(fit, Ym)
    end
end
