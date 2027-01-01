# Q-F6-7 (dec-b-1215, G5): `getLV`, `predict` and `residuals` of the grouped-dispersion fits
# (NB2 / NB1 / Gamma / Beta, grouped and grouped-cov) accept the `Y` with `missing` that the
# fitter accepted. The mask is derived from `missing` (combined with an explicit `mask`);
# `residuals` is `NaN` at unobserved cells. On main these calls are raw MethodErrors.
using Test, GLLVModels, Random

@testset "grouped post-fit calls accept Y with missing (Q-F6-7)" begin
    rng = MersenneTwister(1215)
    p, n, K = 6, 40, 1
    g = [1, 1, 2, 2, 3, 3]
    X = randn(rng, p, n, 1)
    z = randn(rng, n)
    λ = [0.8, 0.6, -0.5, 0.7, 0.4, -0.6]
    η = 0.3 .+ λ .* z' .+ 0.2 .* X[:, :, 1]
    noise = 0.6 .+ 0.8 .* rand(rng, p, n)
    Ycount = round.(Int, exp.(η) .* 3 .* noise)
    Ypos   = exp.(η) .* noise
    Ybeta  = clamp.(1 ./ (1 .+ exp.(-η)) .* (0.8 .+ 0.4 .* rand(rng, p, n)), 0.02, 0.98)
    miss = rand(rng, p, n) .< 0.10
    miss[:, 1] .= false                       # every trait keeps observed cells
    M = .!miss
    M2 = copy(M); M2[2, 5] = false; M2[4, 9] = false   # an extra explicit mask

    # (name, complete Y, placeholder A, placeholder B, fitter, fitter_cov)
    cases = [
        ("NB2",   Ycount, 0,   3,   fit_nb_gllvm_grouped,    fit_nb_gllvm_grouped_cov),
        ("NB1",   Ycount, 0,   2,   fit_nb1_gllvm_grouped,   fit_nb1_gllvm_grouped_cov),
        ("Gamma", Ypos,   1.0, 2.5, fit_gamma_gllvm_grouped, fit_gamma_gllvm_grouped_cov),
        ("Beta",  Ybeta,  0.5, 0.2, fit_beta_gllvm_grouped,  fit_beta_gllvm_grouped_cov),
    ]
    for (name, Yc, ph, ph2, fitter, fitter_cov) in cases
        @testset "$name grouped" begin
            Ym = Matrix{Union{Missing, eltype(Yc)}}(Yc)
            Ym[miss] .= missing
            Yf = ifelse.(miss, eltype(Yc)(ph), Yc)
            Yg = ifelse.(miss, eltype(Yc)(ph2), Yc)   # a different placeholder
            f = fitter(Ym; K = K, group = g)
            Z = getLV(f, Ym)
            @test size(Z) == (n, K)
            @test all(isfinite, Z)
            @test Z == getLV(f, Yf; mask = M)
            @test Z == getLV(f, Yg; mask = M)         # the placeholder does not matter
            @test getLV(f, Ym; mask = M2) == getLV(f, Yf; mask = M2)
            @test getLV(f, Ym; mask = M2) != Z
            P = predict(f, Ym)
            @test P == predict(f, Yf; mask = M)
            @test P == predict(f, Yg; mask = M)
            @test predict(f, Ym; type = :link) == predict(f, Yf; type = :link, mask = M)
            if f isa NBGroupedFit
                R = residuals(f, Ym; rng = MersenneTwister(7))
                @test isnan.(R) == miss
                @test isequal(R, residuals(f, Yf; mask = M, rng = MersenneTwister(7)))
                Rp = residuals(f, Ym; type = :pearson)
                @test isnan.(Rp) == miss
            end
        end
        @testset "$name grouped-cov" begin
            Ym = Matrix{Union{Missing, eltype(Yc)}}(Yc)
            Ym[miss] .= missing
            Yf = ifelse.(miss, eltype(Yc)(ph), Yc)
            Yg = ifelse.(miss, eltype(Yc)(ph2), Yc)
            f = fitter_cov(Ym; X = X, K = K, group = g)
            Z = getLV(f, Ym, X)
            @test all(isfinite, Z)
            @test Z == getLV(f, Yf, X; mask = M)
            @test Z == getLV(f, Yg, X; mask = M)
            @test getLV(f, Ym, X; mask = M2) == getLV(f, Yf, X; mask = M2)
            if f isa NBGroupedCovFit
                @test predict(f, Ym, X) == predict(f, Yf, X; mask = M)
                @test fitted(f, Ym, X) == fitted(f, Yf, X; mask = M)
                R = residuals(f, Ym, X; rng = MersenneTwister(7))
                @test isnan.(R) == miss
                @test isequal(R, residuals(f, Yf, X; mask = M, rng = MersenneTwister(7)))
            end
        end
    end

    # residuals of the Beta, Gamma and NB1 grouped fits, predict of the Beta and Gamma
    # grouped-cov fits, and the Tweedie grouped fit reached the tree after the block above
    # was written; a `Y` with `missing` was a MethodError there.
    Ytw = [rand(rng) < 0.2 ? 0.0 : Ypos[t, s] for t in 1:p, s in 1:n]
    withmiss(Y) = (Z = Matrix{Union{Missing, eltype(Y)}}(Y); Z[miss] .= missing; Z)

    @testset "$name residuals" for (name, Yc, ph, fitter) in [
            ("NB1", Ycount, 0, fit_nb1_gllvm_grouped),
            ("Gamma", Ypos, 1.0, fit_gamma_gllvm_grouped),
            ("Beta", Ybeta, 0.5, fit_beta_gllvm_grouped),
            ("Tweedie", Ytw, 1.0, fit_tweedie_gllvm_grouped)]
        Ym = withmiss(Yc)
        Yf = ifelse.(miss, eltype(Yc)(ph), Yc)
        f = fitter(Ym; K = K, group = g)
        @test getLV(f, Ym) == getLV(f, Yf; mask = M)
        @test predict(f, Ym) == predict(f, Yf; mask = M)
        for type in (:dunnsmyth, :pearson)
            seeded() = name in ("NB1", "Tweedie") ? (; rng = MersenneTwister(7)) : (;)
            R = residuals(f, Ym; type = type, seeded()...)
            @test isnan.(R) == miss
            @test isequal(R, residuals(f, Yf; type = type, mask = M, seeded()...))
        end
    end

    @testset "$name grouped-cov predict" for (name, Yc, ph, fitter) in [
            ("Gamma", Ypos, 1.0, fit_gamma_gllvm_grouped_cov),
            ("Beta", Ybeta, 0.5, fit_beta_gllvm_grouped_cov)]
        Ym = withmiss(Yc)
        Yf = ifelse.(miss, eltype(Yc)(ph), Yc)
        f = fitter(Ym; X = X, K = K, group = g)
        @test predict(f, Ym, X) == predict(f, Yf, X; mask = M)
        @test fitted(f, Ym, X) == fitted(f, Yf, X; mask = M)
    end

    @testset "counts stored as whole floats" begin
        Ym = withmiss(Float64.(Ycount))
        Yi = withmiss(Ycount)
        Yfrac = copy(Ym); Yfrac[1, 1] = 2.5
        for (fitter, fitter_cov) in [(fit_nb_gllvm_grouped, fit_nb_gllvm_grouped_cov),
                                     (fit_nb1_gllvm_grouped, fit_nb1_gllvm_grouped_cov)]
            f = fitter(Ym; K = K, group = g)
            @test getLV(f, Ym) == getLV(f, Yi)
            @test predict(f, Ym) == predict(f, Yi)
            @test isequal(residuals(f, Ym; rng = MersenneTwister(7)),
                          residuals(f, Yi; rng = MersenneTwister(7)))
            @test getLV(f, Float64.(Ycount)) == getLV(f, Ycount)
            @test_throws ArgumentError getLV(f, Yfrac)
            fc = fitter_cov(Ym; X = X, K = K, group = g)
            @test getLV(fc, Ym, X) == getLV(fc, Yi, X)
            fitter_cov === fit_nb_gllvm_grouped_cov || continue   # the NB1 fit has only `getLV`
            @test predict(fc, Ym, X) == predict(fc, Yi, X)
            @test fitted(fc, Ym, X) == fitted(fc, Yi, X)
            @test isequal(residuals(fc, Ym, X; rng = MersenneTwister(7)),
                          residuals(fc, Yi, X; rng = MersenneTwister(7)))
            @test fitted(fc, Float64.(Ycount), X) == fitted(fc, Ycount, X)
            @test_throws ArgumentError predict(fc, Yfrac, X)
            @test_throws ArgumentError residuals(fc, Yfrac, X)
        end
    end

    @testset "complete Y, no mask: unchanged" begin
        f = fit_nb_gllvm_grouped(Ycount; K = K, group = g)
        @test getLV(f, Ycount) == getLV(f, Ycount; mask = trues(p, n))
        @test predict(f, Ycount) == predict(f, Ycount; mask = trues(p, n))
        R = residuals(f, Ycount; rng = MersenneTwister(7))
        @test !any(isnan, R)
    end
end
