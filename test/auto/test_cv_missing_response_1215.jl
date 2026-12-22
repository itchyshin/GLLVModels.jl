# cv_gllvm on a `Y` with `missing` cells. The cells were taken out of the base mask, but for
# every family except Normal the fold fits and the site-mode solver were handed `Y` itself
# and stopped with a raw `MethodError` (`Cannot convert Missing`). The same data with the
# cells marked by `mask` ran. Both spellings now give the same folds, scores and predictions.
using Test, GLLVModels, Random, Distributions, Logging

@testset "cv_gllvm with missing cells equals the mask spelling" begin
    rng = MersenneTwister(20261215)
    p, n = 4, 36
    z = randn(rng, n); lam = [0.8, -0.6, 0.5, 0.9]; b = [0.3, 0.1, -0.2, 0.2]
    eta = [b[i] + lam[i] * z[j] for i in 1:p, j in 1:n]
    Yg = eta .+ 0.5 .* randn(rng, p, n)
    Yc = [rand(rng, Poisson(exp(e + 0.5))) for e in eta]
    Ynb = [rand(rng, NegativeBinomial(3.0, 3.0 / (3.0 + exp(e + 0.5)))) for e in eta]
    Yb = [rand(rng, Binomial(5, 1 / (1 + exp(-e)))) for e in eta]
    Ypos = [rand(rng, Gamma(3.0, exp(e + 0.5) / 3)) for e in eta]
    Ni = fill(5, p, n)
    cells = [(1, 3), (2, 7), (3, 12), (4, 20), (2, 30)]
    msk = trues(p, n); for c in cells; msk[c...] = false; end
    wm(Y) = (Z = Matrix{Union{Missing, eltype(Y)}}(Y); for c in cells; Z[c...] = missing; end; Z)
    same(a, b) = isequal(a.loglik, b.loglik) && isequal(a.predictions, b.predictions) &&
                 isequal(a.residuals, b.residuals)

    cases = Any[
        ("Poisson", Yc, Poisson(), (;)),
        ("NegativeBinomial", Ynb, NegativeBinomial(), (;)),
        ("Binomial", Yb, Binomial(), (; N = Ni)),
        ("Gamma", Ypos, Gamma(), (;)),
    ]
    with_logger(NullLogger()) do
        for (label, Y0, fam, kw) in cases
            @testset "$label" begin
                run(Y; k...) = cv_gllvm(Y; k_folds = 2, family = fam, K = 1, rng = MersenneTwister(5), kw..., k...)
                ref = run(Y0; mask = msk)             # the spelling that already worked
                r = run(wm(Y0))                       # main: MethodError
                @test same(r, ref)
                @test isfinite(r.loglik)
                # the unobserved cells are in no fold: no prediction, no residual
                @test all(isnan(r.predictions[c...]) && isnan(r.residuals[c...]) for c in cells)
                @test count(!isnan, r.predictions) == count(msk)
                # `missing` together with the matching mask (one family is enough: same code path)
                label == "Poisson" && @test same(run(wm(Y0); mask = msk), ref)
            end
        end
        @testset "site and species folds (Poisson)" begin
            for split in (:site, :species)
                run(Y; k...) = cv_gllvm(Y; k_folds = 2, split = split, family = Poisson(), K = 1,
                                        rng = MersenneTwister(7), k...)
                @test same(run(wm(Yc)), run(Yc; mask = msk))
            end
        end
        @testset "Gaussian and complete-data calls are unchanged" begin
            a = cv_gllvm(wm(Yg); k_folds = 3, K = 1, rng = MersenneTwister(5))
            @test isfinite(a.loglik)
            b1 = cv_gllvm(Yc; k_folds = 3, family = Poisson(), K = 1, rng = MersenneTwister(5))
            b2 = cv_gllvm(Matrix{Union{Missing, Int}}(Yc); k_folds = 3, family = Poisson(), K = 1,
                          rng = MersenneTwister(5))
            @test same(b1, b2)
        end
    end
end
