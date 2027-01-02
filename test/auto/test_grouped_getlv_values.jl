using GLLVModels, Test, Random
import Distributions

# `getLV` on a grouped-dispersion fit scored responses that the fitters refuse. A NaN gave a
# score of exactly 0 (the mode search stops at its start), a negative count, a negative
# Gamma response or a Beta response of 0 or 1 gave a shifted finite score, and a NaN in `X`
# at an observed cell of a covariate fit gave 0 as well. They are now ArgumentErrors with the
# fitters' message. Cells the mask marks unobserved are still not read. A Gamma response of
# exactly 0 (a rounded small value) stays accepted and gives the limit of y -> 0+.
@testset "getLV on grouped fits refuses out-of-support responses and a non-finite Xγ" begin
    rng = MersenneTwister(20261215)
    p, n = 4, 40
    Λ = reshape([0.8, -0.5, 0.4, 0.3], p, 1)
    β = [1.5, 0.5, 1.5, 0.2]
    η = β .+ Λ * randn(rng, n)'
    μ = exp.(η)
    Yc = [rand(rng, Distributions.NegativeBinomial(3.0, 3.0 / (3.0 + μ[t, i]))) for t in 1:p, i in 1:n]
    Yg = [rand(rng, Distributions.Gamma(4.0, μ[t, i] / 4.0)) for t in 1:p, i in 1:n]
    pr = 1 ./ (1 .+ exp.(-(η .- 1.5)))
    Yb = [clamp(rand(rng, Distributions.Beta(pr[t, i] * 8, (1 - pr[t, i]) * 8)), 1e-4, 1 - 1e-4)
          for t in 1:p, i in 1:n]
    X = randn(rng, p, n, 1)
    g = [1, 1, 2, 2]
    kw = (K = 1, group = g, iterations = 30)
    put(Y, v) = (Yb2 = copy(Y); Yb2[2, 3] = v; Yb2)
    function refused(f, needle)
        err = try
            f()
        catch e
            e
        end
        @test err isa ArgumentError
        err isa ArgumentError && @test occursin(needle, err.msg)
    end

    nox = (("NB2", fit_nb_gllvm_grouped(Yc; kw...), Yc, (-4,)),
           ("NB1", GLLVModels.fit_nb1_gllvm_grouped(Yc; kw...), Yc, (-4,)),
           ("Gamma", fit_gamma_gllvm_grouped(Yg; kw...), Yg, (-1.0, NaN, Inf)),
           ("Beta", fit_beta_gllvm_grouped(Yb; kw...), Yb, (0.0, 1.0, 1.7, NaN)))
    for (name, fit, Y, bads) in nox
        @testset "$name" begin
            Z0 = getLV(fit, Y)
            @test size(Z0) == (n, 1) && all(isfinite, Z0)
            for v in bads
                refused(() -> getLV(fit, put(Y, v)), "getLV: Y[2, 3]")
            end
            # the same value at a cell the mask marks unobserved is not read
            m = trues(p, n); m[2, 3] = false
            Zm = getLV(fit, Y; mask = m)
            for v in bads
                @test getLV(fit, put(Y, v); mask = m) == Zm
            end
        end
    end

    @testset "Gamma: a zero from rounding is scored as the limit" begin
        for (fit, args) in ((fit_gamma_gllvm_grouped(Yg; kw...), ()),
                            (fit_gamma_gllvm_grouped_cov(Yg; X = X, kw...), (X,)))
            Z0 = getLV(fit, put(Yg, 0.0), args...)
            @test all(isfinite, Z0)
            @test Z0 ≈ getLV(fit, put(Yg, 1e-10), args...) atol = 1e-6
        end
    end

    cov = (("NB2 cov", fit_nb_gllvm_grouped_cov(Yc; X = X, kw...), Yc, -4),
           ("NB1 cov", GLLVModels.fit_nb1_gllvm_grouped_cov(Yc; X = X, kw...), Yc, -4),
           ("Gamma cov", fit_gamma_gllvm_grouped_cov(Yg; X = X, kw...), Yg, -1.0),
           ("Beta cov", fit_beta_gllvm_grouped_cov(Yb; X = X, kw...), Yb, 0.0))
    for (name, fit, Y, v) in cov
        @testset "$name" begin
            Z0 = getLV(fit, Y, X)
            @test size(Z0) == (n, 1) && all(isfinite, Z0)
            refused(() -> getLV(fit, put(Y, v), X), "getLV: Y[2, 3]")
            for xv in (NaN, Inf)
                Xb = copy(X); Xb[2, 3, 1] = xv
                refused(() -> getLV(fit, Y, Xb), "trait 2, unit 3")
                m = trues(p, n); m[2, 3] = false
                @test getLV(fit, Y, Xb; mask = m) == getLV(fit, Y, X; mask = m)
            end
        end
    end
end
