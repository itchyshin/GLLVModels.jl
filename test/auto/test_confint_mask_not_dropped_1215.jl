# confint / stderror / vcov with a `mask` on fit types whose interval code has no mask
# keyword. The keyword went into the adapter's `kwargs...` and was dropped, so the call
# returned the intervals of the all-cells objective, equal to the unmasked ones, with no
# message. It is now refused, as it already was for the fit types that call
# `_ci_refuse_mask` themselves. A mask with no `false` entry is the unmasked call and passes.
using Test, GLLVModels, Random, Distributions, Logging

@testset "confint refuses a mask it cannot use" begin
    rng = MersenneTwister(20261215)
    p, n = 4, 50
    z = randn(rng, n); lam = [0.8, -0.5, 0.6, 0.3]
    eta = 0.3 .+ lam * z'
    Yg = eta .+ 0.5 .* randn(rng, p, n)
    Yc = [rand(rng, Poisson(exp(e))) for e in eta]
    Ypos = exp.(Yg)
    Yb = [rand(rng, Binomial(5, 1 / (1 + exp(-e)))) for e in eta]
    keep = rand(rng, p, n) .> 0.3
    Yz = Yc .* keep; Ypz = Ypos .* keep; Ybz = Yb .* keep
    Yu = clamp.(1 ./ (1 .+ exp.(-Yg)), 0.01, 0.99); Yuz = Yu .* keep
    X = randn(rng, p, n, 1)
    msk = trues(p, n); for c in [(2, 3), (1, 7), (4, 20), (3, 11), (2, 40)]; msk[c...] = false; end
    full = trues(p, n)

    # (label, Y, fitter, confint keywords, fit type)
    cases = Any[
        ("ZIP", Yz, Y -> fit_zip_gllvm(Y; K = 1), (;), ZIPFit),
        ("ZINB", Yz, Y -> fit_zinb_gllvm(Y; K = 1), (;), ZINBFit),
        ("ZIB", Ybz, Y -> fit_zib_gllvm(Y; K = 1, N = 5), (; N = fill(5, p, n)), ZIBFit),
        ("hurdle Poisson", Yz, Y -> fit_hurdle_poisson_gllvm(Y; K = 1), (;), HurdlePoissonFit),
        ("hurdle NB", Yz, Y -> fit_hurdle_nb_gllvm(Y; K = 1), (;), HurdleNBFit),
        ("delta Gamma", Ypz, Y -> fit_delta_gamma_gllvm(Y; K = 1), (;), DeltaGammaFit),
        ("delta lognormal", Ypz, Y -> fit_delta_lognormal_gllvm(Y; K = 1), (;), DeltaLogNormalFit),
        ("Beta hurdle", Yuz, Y -> fit_beta_hurdle_gllvm(Y; K = 1), (;), BetaHurdleFit),
        ("lognormal", Ypos, Y -> fit_lognormal_gllvm(Y; K = 1), (;), LognormalFit),
        ("quadratic", Yc, Y -> fit_quadratic_gllvm(Y; family = Poisson(), K = 1), (;), QuadraticFit),
        ("row random", Yc, Y -> fit_gllvm(Y; family = Poisson(), K = 1, row_eff = :random), (;), RowRandomFit),
        ("gllvmTMB zi_poisson", Yz, Y -> fit_zi_gllvm(Y; family = ZiPoisson(), K = 1), (;), ZiFit),
        ("ZIP, covariate", Yz, Y -> fit_zip_gllvm_cov(Y; X = X, K = 1), (; X = X), ZIPCovFit),
        ("ZINB, covariate", Yz, Y -> fit_zinb_gllvm_cov(Y; X = X, K = 1), (; X = X), ZINBCovFit),
    ]
    with_logger(NullLogger()) do
        for (label, Y, fitter, kw, T) in cases
            @testset "$label" begin
                fit = fitter(Y)
                @test fit isa T
                @test fit isa GLLVModels._NoMaskKeywordCIFit
                # none of the fitters used here reads a `missing` cell as unobserved (the
                # variational delta-Gamma fitter `fit_delta_gamma_gllvm_va` does)
                @test_throws Exception fitter(Matrix{Union{Missing, eltype(Y)}}(Y) .* ifelse.(msk, 1, missing))
                ref = confint(fit, Y; kw...)
                e = try confint(fit, Y; mask = msk, kw...); nothing catch err; err end
                @test e isa ArgumentError                       # main: returned `ref`, mask dropped
                @test e isa ArgumentError && occursin("mask is not supported for $(nameof(T))", e.msg)
                # these types cannot read `missing` cells, so the message must not advise them
                @test e isa ArgumentError && !occursin("Pass a Y with `missing`", e.msg)
                @test e isa ArgumentError && occursin("not available for this fit type", e.msg)
                # `stderror` has no method for every one of these fit types
                applicable(stderror, fit, Y) && @test_throws ArgumentError stderror(fit, Y; mask = msk, kw...)
                @test_throws ArgumentError vcov(fit, Y; mask = msk, kw...)
                @test_throws ArgumentError confint(fit, Y; mask = trues(p, n + 1), kw...)
                # an all-observed mask is the unmasked call
                @test isequal(confint(fit, Y; mask = full, kw...).se, ref.se)
            end
        end
        # Every fit type of `confint(fit, Y)`: its adapter takes the keyword or the type is on
        # the refusal list, so a type added later cannot drop a mask in silence.
        @testset "no interval adapter drops the keyword" begin
            for T in Base.uniontypes(GLLVModels._CIFit)
                ms = [m for m in methods(GLLVModels._family_ci)
                      if T <: Base.unwrap_unionall(m.sig).parameters[2]]
                @test length(ms) == 1
                takes = all(m -> :mask in Base.kwarg_decl(m), ms)
                @test takes || T <: GLLVModels._NoMaskKeywordCIFit
            end
        end
        @testset "types with a mask route are not touched" begin
            fit = fit_gllvm(Yc; family = Poisson(), K = 1, mask = msk)
            @test !(fit isa GLLVModels._NoMaskKeywordCIFit)
            @test all(isfinite, confint(fit, Yc; mask = msk).se)
        end
    end
end
