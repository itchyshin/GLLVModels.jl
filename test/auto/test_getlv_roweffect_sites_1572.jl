using GLLVModels, Test, StableRNGs, LinearAlgebra
using Distributions: Poisson, Binomial, NegativeBinomial

# `getLV` on a fixed row-effect fit with a `Y` of another number of sites.
#
# A `RowEffectFit` stores one row effect per training site. `getLV` looped over the columns
# of the `Y` it was given and read `ρ` under `@inbounds`. With more sites than the fit it
# read past the end of `ρ`: the scores of the extra sites were finite, came from whatever
# was in memory, and changed from call to call (24 of 60 simulated fits, and 6 of 6 real
# fits). With fewer sites it paired the columns with the first row effects, whichever sites
# they were. `ordination` and `extract_latent_scores` go through `getLV`. `row_effects`
# already refused, and `predict` stopped with a broadcast error.

const _GRS1572 = GLLVModels

# A fit object at known parameters and counts drawn from it (no optimiser involved).
function _grs1572_fit(rng, family; p = 6, n = 12, K = 2)
    β = 0.8 .+ 0.5 .* randn(rng, p)
    ρ = vcat(0.0, 0.8 .* randn(rng, n - 1))
    Λ = 0.6 .* randn(rng, p, K)
    Z = randn(rng, K, n)
    Y = Matrix{Int}(undef, p, n)
    for s in 1:n, t in 1:p
        η = β[t] + ρ[s] + dot(Λ[t, :], Z[:, s])
        Y[t, s] = family isa Poisson ? rand(rng, Poisson(exp(η))) :
                  family isa NegativeBinomial ? rand(rng, NegativeBinomial(3.0, 3.0 / (3.0 + exp(η)))) :
                  rand(rng, Binomial(1, inv(1 + exp(-(η - 0.8)))))
    end
    β = family isa Binomial ? β .- 0.8 : β
    disp = family isa NegativeBinomial ? 3.0 : NaN
    link = family isa Binomial ? LogitLink() : LogLink()
    return RowEffectFit(family, β, ρ, Λ, disp, link, -1.0, true, 1), Y
end

@testset "getLV(::RowEffectFit): Y must have the fitted sites (refs #1572)" begin
    @testset "$(nameof(typeof(family)))" for family in (Poisson(), NegativeBinomial(), Binomial())
        fit, Y = _grs1572_fit(StableRNG(1572), family)
        p, n = size(Y)
        S = getLV(fit, Y; rotate = false)
        @test size(S) == (n, 2) && all(isfinite, S)
        @test getLV(fit, Y; rotate = false) == S

        # The score of site s is the mode of its own log-posterior, with its own row effect:
        # the score of that log-posterior vanishes there.
        fam = _GRS1572._cov_family(fit.family, fit.dispersion)
        for s in 1:n
            η = fit.β .+ fit.ρ[s] .+ fit.Λ * S[s, :]
            μ = _GRS1572.linkinv.(Ref(fit.link), η)
            me = _GRS1572.mu_eta.(Ref(fit.link), η)
            sc = _GRS1572._glm_score.(Ref(fam), μ, ones(Int, p), me, Y[:, s])
            @test maximum(abs, fit.Λ' * sc .- S[s, :]) < 1e-6
        end

        more = hcat(Y, Y[:, 1:5])
        less = Y[:, 1:(n - 5)]
        for (Yw, nw) in ((more, n + 5), (less, n - 5))
            err = try getLV(fit, Yw; rotate = false); nothing catch e; e end
            @test err isa DimensionMismatch
            if err isa DimensionMismatch
                @test occursin("Y has $nw site columns", err.msg)
                @test occursin("fit on $n sites", err.msg)
            end
            @test_throws DimensionMismatch getLV(fit, Yw)
            @test_throws DimensionMismatch ordination(fit, Yw)
            @test_throws DimensionMismatch extract_latent_scores(fit, Yw)
        end
        # A `missing` cell does not change the rule.
        Ym = Matrix{Union{Missing, Int}}(more); Ym[2, 3] = missing
        @test_throws DimensionMismatch getLV(fit, Ym)
    end

    @testset "a real fit" begin
        _, Y = _grs1572_fit(StableRNG(7), Poisson(); p = 5, n = 14, K = 1)
        fit = fit_gllvm(Y; family = Poisson(), K = 1, row_eff = :fixed)
        @test length(fit.ρ) == 14
        @test size(getLV(fit, Y)) == (14, 1)
        @test_throws DimensionMismatch getLV(fit, hcat(Y, Y[:, 1:3]))
        @test_throws DimensionMismatch getLV(fit, Y[:, 1:10])
    end

    @testset "random row effects are not tied to the fitted sites" begin
        # A random row effect is integrated per site, so new sites can be scored.
        rng = StableRNG(11)
        p, n, K = 5, 10, 1
        fit = RowRandomFit(Poisson(), 0.8 .+ 0.3 .* randn(rng, p), 0.5 .* randn(rng, p, K), 0.6, NaN,
                           LogLink(), -1.0, true, 1)
        Y = rand(rng, 0:6, p, n)
        S = getLV(fit, Y; rotate = false)
        @test getLV(fit, hcat(Y, Y[:, 1:3]); rotate = false)[1:n, :] == S
        @test getLV(fit, Y[:, 1:6]; rotate = false) == S[1:6, :]
    end
end
