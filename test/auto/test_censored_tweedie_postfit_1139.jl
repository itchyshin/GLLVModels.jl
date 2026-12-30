# getLV, predict and residuals for CensoredPoissonFit (with its censoring limits) and for
# TweediePerTraitPowerFit (refs #1139, #788, #1534).
using GLLVModels, Test, Distributions, LinearAlgebra, StableRNGs
const GM = GLLVModels

@testset "CensoredPoissonFit: getLV, predict, residuals" begin
    p, n, K, C = 5, 60, 1, 4
    rng = StableRNG(1139)
    O = 0.5 .* randn(rng, p, n)
    η0 = 0.9 .+ O .+ [0.7, 0.5, -0.4, 0.6, 0.3] * randn(rng, 1, n)
    Yfull = [rand(rng, Poisson(exp(e))) for e in η0]
    cens = Yfull .>= C
    Y = ifelse.(cens, C, Yfull)
    L = copy(Y); U = ifelse.(cens, typemax(Int), Y)
    f = fit_censored_poisson_gllvm(Y; K = K, censored = cens, offset = O)
    @test f.offset == O

    # The mode maximises the censored log-posterior, written out here.
    Z = getLV(f, Y; rotate = false)
    @test size(Z) == (n, K)
    logpost(z, s) = -z^2 / 2 + sum(1:p) do t
        d = Poisson(exp(f.β[t] + O[t, s] + f.Λ[t, 1] * z))
        cens[t, s] ? log(sum(pdf.(d, C:200))) : logpdf(d, Y[t, s])
    end
    for s in 1:n, h in (-1e-3, 1e-3)
        @test logpost(Z[s, 1], s) > logpost(Z[s, 1] + h, s)
    end

    # A Y of the training size takes the fit's limits, however they were given.
    @test Z == getLV(f, Y; censored = cens, rotate = false)
    @test Z == getLV(f, Y; lower = L, upper = U, rotate = false)
    @test Z == getLV(f, ifelse.(cens, 0, Y); rotate = false)       # censored cells are not read
    @test maximum(abs, Z .- getLV(f, Y; censored = falses(p, n), rotate = false)) > 1e-2
    @test abs.(getLV(f, Y)) ≈ abs.(Z)

    η = predict(f, Y; type = :link)
    @test η ≈ f.β .+ O .+ f.Λ * Z' atol = 1e-12
    @test predict(f, Y) ≈ exp.(η)
    @test fitted(f, Y) == predict(f, Y)
    @test predict(f, Y; type = :link, modes = :training, offset = O .+ 1) ≈ η .+ 1

    # Other data: the pattern and the offset must be given.
    @test_throws ArgumentError predict(f, Y[:, 1:10])
    @test predict(f, Y[:, 1:10]; censored = cens[:, 1:10], offset = O[:, 1:10]) ≈ exp.(η[:, 1:10])

    R = residuals(f, Y; rng = StableRNG(3))
    v = StableRNG(3)
    for s in 1:n, t in 1:p
        d = Poisson(exp(η[t, s])); lo = cdf(d, Y[t, s] - 1)
        hi = cens[t, s] ? 1.0 : cdf(d, Y[t, s])
        @test R[t, s] ≈ quantile(Normal(), lo + (hi - lo) * rand(v)) atol = 1e-7
    end
    @test_throws ArgumentError residuals(f, Y; type = :pearson)
    @test_throws ArgumentError getLV(f, Y; censored = cens, lower = L, upper = U)
    @test_throws ArgumentError getLV(f, Y; lower = L)
    @test_throws ArgumentError getLV(f, Y; censored = cens[:, 1:3])
    @test_throws ArgumentError getLV(f, Y[1:3, :])

    # Missing cells, and cells outside the mask, are left out.
    msk = trues(p, n); msk[2, 5] = false; msk[4, 9] = false
    Ym = Matrix{Union{Missing, Int}}(Y); Ym[2, 5] = missing; Ym[4, 9] = missing
    @test getLV(f, Ym; rotate = false) == getLV(f, Y; mask = msk, rotate = false)
    Rm = residuals(f, Ym; rng = StableRNG(4))
    @test isnan(Rm[2, 5]) && isnan(Rm[4, 9]) && count(isnan, Rm) == 2

    # Without censoring the methods are those of a Poisson fit with the same parameters.
    g = CensoredPoissonFit(f.β, f.Λ, f.link, 0.0, true, 0, f.theta_packed, Yfull, zeros(Int, p, n))
    @test g.offset === nothing
    q = fit_poisson_gllvm(Yfull; K = K)
    g = CensoredPoissonFit(q.β, q.Λ, q.link, 0.0, true, 0, f.theta_packed, Yfull, zeros(Int, p, n))
    @test predict(g, Yfull) ≈ predict(q, Yfull) rtol = 1e-7
    @test extract_latent_scores(f, Y) == Z
end

@testset "TweediePerTraitPowerFit: getLV, predict, residuals" begin
    p, n = 4, 50
    rng = StableRNG(788)
    Y = [rand(rng) < 0.2 ? 0.0 : exp(0.3 * randn(rng) + 0.2 * t) for t in 1:p, s in 1:n]
    O = [0.6 * sin(s) + 0.1 * t for t in 1:p, s in 1:n]
    β, Λ = [0.1, 0.3, 0.5, 0.7], reshape([0.6, 0.5, -0.4, 0.3], p, 1)
    φ, group, link = [0.6, 1.1], [1, 2, 2, 1], LogLink()
    make(pw, off) = TweediePerTraitPowerFit(β, Λ, φ, pw, group, link, 0.0, true, 0, :observed, off)

    # Equal powers: exactly the shared-power fit.
    shared = TweedieGroupedFit(β, Λ, φ, 1.5, group, link, 0.0, true, 0, :observed, true, O)
    equal = make(fill(1.5, p), O)
    @test getLV(equal, Y) == getLV(shared, Y)
    @test predict(equal, Y) == predict(shared, Y)
    @test residuals(equal, Y; type = :pearson) == residuals(shared, Y; type = :pearson)
    @test residuals(equal, Y; rng = StableRNG(1)) == residuals(shared, Y; rng = StableRNG(1))

    # Different powers: each species uses its own.
    pw = [1.2, 1.4, 1.6, 1.8]
    fit = make(pw, O)
    Z = getLV(fit, Y; rotate = false)
    logpost(z, s) = -z^2 / 2 + sum(1:p) do t
        GM.tweedie_logpdf(Y[t, s], exp(β[t] + O[t, s] + Λ[t, 1] * z), φ[group[t]], pw[t])
    end
    for s in 1:n, h in (-1e-2, 1e-2)
        @test logpost(Z[s, 1], s) > logpost(Z[s, 1] + h, s)
    end
    η = predict(fit, Y; type = :link)
    @test η ≈ β .+ O .+ Λ * Z'
    @test fitted(fit, Y) ≈ exp.(η)
    @test residuals(fit, Y; type = :pearson) ≈
          [(Y[t, s] - exp(η[t, s])) / sqrt(φ[group[t]] * exp(η[t, s])^pw[t]) for t in 1:p, s in 1:n]
    R = residuals(fit, Y; rng = StableRNG(2))
    v = StableRNG(2)
    for s in 1:n, t in 1:p
        μ = exp(η[t, s]); ph = φ[group[t]]
        u = Y[t, s] == 0 ? rand(v) * exp(-μ^(2 - pw[t]) / (ph * (2 - pw[t]))) :
            GM.tweedie_cdf(Y[t, s], μ, ph, pw[t])
        @test R[t, s] ≈ quantile(Normal(), clamp(u, 1e-12, 1 - 1e-12)) atol = 1e-8
    end
    msk = trues(p, n); msk[3, 7] = false
    @test isnan(residuals(fit, Y; mask = msk)[3, 7])
    @test_throws ArgumentError predict(fit, Y[:, 1:5])
    @test make(pw, nothing).offset === nothing

    # The fitter keeps the offset.
    est = fit_tweedie_gllvm_grouped(Y .* exp.(O); K = 1, power_group = :species, offset = O,
                                    iterations = 30)
    @test est isa TweediePerTraitPowerFit
    @test est.offset == O
    @test size(getLV(est, Y .* exp.(O))) == (n, 1)
    @test extract_latent_scores(est, Y .* exp.(O)) == getLV(est, Y .* exp.(O); rotate = false)
end
