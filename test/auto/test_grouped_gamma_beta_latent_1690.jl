# #1690: communality / link_residual / sigma_y_site / correlation for the grouped
# Gamma and Beta fits and the Student-t fit (no method before: MethodError).
using Test, Random, LinearAlgebra
using GLLVModels
using GLLVModels: link_residual, sigma_y_site, communality, correlation
using GLLVModels.Distributions: Gamma as DGamma, Beta as DBeta, TDist

@testset "#1690 grouped Gamma/Beta and Student-t latent-scale extractors" begin
    Random.seed!(1)
    p, n = 5, 120
    z = randn(n); L = collect(range(0.8, 0.3, length = p))
    η = L .* z' .+ 0.2
    Yg = [rand(DGamma(3.0, exp(η[t, s]) / 3.0)) for t in 1:p, s in 1:n]
    Yb = [clamp(rand(DBeta(10 / (1 + exp(-η[t, s])), 10 - 10 / (1 + exp(-η[t, s])))), 1e-4, 1 - 1e-4) for t in 1:p, s in 1:n]
    Yt = [η[t, s] + 0.5 * rand(TDist(5.0)) for t in 1:p, s in 1:n]
    fits = ("Gamma" => (fit_gllvm(Yg; family = GLLVModels.Gamma(), K = 1, disp_group = :species), Yg),
            "Beta"  => (fit_gllvm(Yb; family = GLLVModels.Beta(), K = 1), Yb),
            "StudentT" => (fit_gllvm(Yt; family = GLLVModels.StudentTFamily(5.0, 0.5), K = 1), Yt))
    for (nm, (f, Y)) in fits
        @testset "$nm" begin
            lr = link_residual(f, Y)
            Σ = sigma_y_site(f, Y)
            c2 = communality(f, Y)
            R = correlation(f, Y)
            @test length(lr) == p && all(isfinite, lr) && all(>(0), lr)
            @test Σ ≈ f.Λ * f.Λ' + Diagonal(lr)
            @test c2 ≈ diag(f.Λ * f.Λ') ./ diag(Σ)
            @test all(0 .<= c2 .<= 1)
            @test all(isapprox.(diag(R), 1.0))
            # masked call runs and keeps the same shape
            @test length(communality(f, Y; mask = trues(size(Y)))) == p
        end
    end
    # Grouped Beta/Gamma with a single shared group must equal the ungrouped fit's
    # link residual when both carry the same dispersion.
    f, Y = fits[1].second
    g = f.group
    @test link_residual(f, Y) ≈ [GLLVModels._link_residual_one(GLLVModels.Gamma(1.0, 1.0), f.link,
        GLLVModels._trait_mean_fitted(f, Y)[t], f.α[g[t]]) for t in 1:p]
end

# Known-parameter grouped fits (no optimiser): the values are written out by hand from
# trigamma, the stored offset and the public getLV, with unsorted, unequal dispersion groups,
# so the per-group lookup `disp[group[t]]`, the offset and the mask are all exercised.
@testset "#1690 grouped Gamma/Beta link residual against hand-written trigamma forms" begin
    rng = Random.MersenneTwister(1690)
    p, n = 6, 30
    β = [0.4, -0.2, 0.1, 0.3, -0.5, 0.2]
    Λ = reshape([0.7, 0.4, -0.3, 0.5, 0.2, -0.6], p, 1)
    group = [2, 1, 2, 1, 3, 3]                       # unsorted species -> group map
    O = 0.3 .* randn(rng, p, n)
    Z = randn(rng, n)
    ηtrue = [β[t] + Λ[t, 1] * Z[s] + O[t, s] for t in 1:p, s in 1:n]
    Yg = [rand(rng, DGamma(2.0, exp(ηtrue[t, s]) / 2.0)) for t in 1:p, s in 1:n]
    Yb = [clamp(rand(rng, DBeta(8 / (1 + exp(-ηtrue[t, s])), 8 - 8 / (1 + exp(-ηtrue[t, s])))), 1e-4, 1 - 1e-4)
          for t in 1:p, s in 1:n]
    α = [1.5, 4.0, 12.0]
    φ = [3.0, 9.0, 30.0]
    fg = GLLVModels.GammaGroupedFit(β, Λ, α, group, GLLVModels.LogLink(), 0.0, true, 0, :observed,
                                    falses(3), O, falses(3))
    fb = GLLVModels.BetaGroupedFit(β, Λ, φ, group, GLLVModels.LogitLink(), 0.0, true, 0, :observed,
                                   falses(3), O)
    mask = trues(p, n); mask[1, 1:5] .= false; mask[4, 1:20] .= false; mask[:, 9] .= false
    for m in (nothing, mask)
        mk = m === nothing ? trues(p, n) : m
        # hand-written per-trait mean of the fitted means over the observed cells
        function hand_mean(f, Y)
            Zh = getLV(f, Y; rotate = false, mask = m)
            η = f.β .+ f.Λ * Zh' .+ O
            return [sum(1 / (1 + exp(-η[t, s])) for s in 1:n if mk[t, s]) / count(mk[t, :]) for t in 1:p]
        end
        # Gamma-log: trigamma(alpha of the trait's group), independent of the mean
        @test link_residual(fg, Yg; mask = m) ≈ [GLLVModels.trigamma(α[group[t]]) for t in 1:p]
        # Beta-logit: trigamma(mu phi) + trigamma((1 - mu) phi) at the hand-computed mean
        μ = hand_mean(fb, Yb)
        want = [GLLVModels.trigamma(μ[t] * φ[group[t]]) + GLLVModels.trigamma((1 - μ[t]) * φ[group[t]]) for t in 1:p]
        @test link_residual(fb, Yb; mask = m) ≈ want
        for (f, Y) in ((fg, Yg), (fb, Yb))
            lr = link_residual(f, Y; mask = m)
            @test sigma_y_site(f, Y; mask = m) ≈ Λ * Λ' + Diagonal(lr)
            @test communality(f, Y; mask = m) ≈ diag(Λ * Λ') ./ (diag(Λ * Λ') .+ lr)
        end
    end
    # the stored offset is honoured: a fit without it gives a different Beta residual
    fb0 = GLLVModels.BetaGroupedFit(β, Λ, φ, group, GLLVModels.LogitLink(), 0.0, true, 0, :observed,
                                    falses(3), nothing)
    @test !isapprox(link_residual(fb0, Yb), link_residual(fb, Yb); atol = 1e-6)
end

# Audit follow-up: the first testset only fits one-group-per-trait (G = p) fits, and its
# "single shared group" check recomputes the same fit's own residual. Here real fits are made
# with (i) a genuinely shared grouping (G = 2 < p = 6, two or more traits per group, unsorted
# labels) and (ii) the ungrouped default, and the grouping must visibly matter.
@testset "#1690 shared-group and ungrouped fits (grouping is not ignored)" begin
    rng = Random.MersenneTwister(16901)
    p, n = 6, 150
    β = [0.4, -0.2, 0.1, 0.3, -0.5, 0.2]
    Λ = reshape([0.7, 0.4, -0.3, 0.5, 0.2, -0.6], p, 1)
    group = [2, 1, 2, 1, 2, 2]                 # unsorted labels, G = 2, group sizes 2 and 4
    αtrue = [2.0, 12.0]                        # group 1 = low shape, group 2 = high shape
    φtrue = [4.0, 40.0]
    Z = randn(rng, n)
    η = [β[t] + Λ[t, 1] * Z[s] for t in 1:p, s in 1:n]
    Yg = [rand(rng, DGamma(αtrue[group[t]], exp(η[t, s]) / αtrue[group[t]])) for t in 1:p, s in 1:n]
    μb = 1 ./ (1 .+ exp.(-η))
    Yb = [clamp(rand(rng, DBeta(μb[t, s] * φtrue[group[t]], (1 - μb[t, s]) * φtrue[group[t]])), 1e-4, 1 - 1e-4)
          for t in 1:p, s in 1:n]
    # Tolerance: the optimiser stops at g_tol = 1e-5, so loglik and the dispersions are resolved
    # far below these; 1e-3 on a loglik of order 1e2-1e3 is loose enough to be safe.
    ll_tol = 1e-3

    for (nm, fgrp, fshared, Y, dispname, truth) in (
            ("Gamma", GLLVModels.fit_gamma_gllvm_grouped, GLLVModels.fit_gamma_gllvm, Yg, :α, αtrue),
            ("Beta", GLLVModels.fit_beta_gllvm_grouped, GLLVModels.fit_beta_gllvm, Yb, :φ, φtrue))
        @testset "$nm" begin
            fG = fgrp(Y; K = 1, group = group)                    # shared groups, G = 2
            fP = fgrp(Y; K = 1)                                   # one group per trait, G = p
            fO = fgrp(Y; K = 1, group = ones(Int, p))             # one group for all, G = 1
            disp(f) = getfield(f, dispname)
            # number of dispersion parameters equals the number of groups
            @test length(disp(fG)) == 2 && length(disp(fP)) == p && length(disp(fO)) == 1
            # traits in a group get the identical dispersion; the two groups differ
            dt = [disp(fG)[g] for g in fG.group]
            @test dt[1] == dt[3] == dt[5] == dt[6]
            @test dt[2] == dt[4]
            @test dt[1] != dt[2]
            @test dt[2] < dt[1]                                   # traits 2,4 are the low group
            @test isapprox(dt[2], truth[1]; rtol = 0.5) && isapprox(dt[1], truth[2]; rtol = 0.5)
            # per-trait dispersions are not collapsed to two values
            @test length(unique(round.(disp(fP); digits = 6))) > 2
            # nested models on the same data: G=1 <= G=2 <= G=p in loglik, and all differ
            @test fO.loglik <= fG.loglik + ll_tol
            @test fG.loglik <= fP.loglik + ll_tol
            @test fG.loglik - fO.loglik > 1.0                     # separated shapes: real gain
            @test abs(fP.loglik - fG.loglik) > 1e-6
            # latent-scale extractors honour the grouping on a real fit
            lrG = link_residual(fG, Y)
            @test all(isfinite, lrG) && all(>(0), lrG)
            if nm == "Gamma"                                      # trigamma(alpha) is mean-free
                @test lrG[1] == lrG[3] == lrG[5] == lrG[6]
                @test lrG[2] == lrG[4]
                @test lrG[1] != lrG[2]
                @test lrG ≈ [GLLVModels.trigamma(disp(fG)[g]) for g in fG.group]
            end
            @test !isapprox(lrG, link_residual(fO, Y); rtol = 1e-3)
            # ungrouped (shared) fit == the explicit single-group fit
            fS = fshared(Y; K = 1)
            @test disp(fS) isa Real
            @test isapprox(disp(fS), disp(fO)[1]; rtol = 1e-3)
            @test isapprox(fS.loglik, fO.loglik; atol = ll_tol)
            @test isapprox(link_residual(fS, Y), link_residual(fO, Y); rtol = 1e-3)
        end
    end

    # The public default call. Beta is coerced to one dispersion per trait, so it must equal the
    # explicit `disp_group = :species` and the explicit identity grouping exactly. Gamma has no
    # coerce: the default is the shared fit, and an explicit one-group vector reproduces it.
    bd = fit_gllvm(Yb; family = GLLVModels.Beta(), K = 1)
    bs = fit_gllvm(Yb; family = GLLVModels.Beta(), K = 1, disp_group = :species)
    bi = fit_gllvm(Yb; family = GLLVModels.Beta(), K = 1, disp_group = collect(1:p))
    @test bd isa GLLVModels.BetaGroupedFit && length(bd.φ) == p
    @test bd.φ == bs.φ == bi.φ && bd.loglik == bs.loglik == bi.loglik
    bg = fit_gllvm(Yb; family = GLLVModels.Beta(), K = 1, disp_group = group)
    @test length(bg.φ) == 2 && bg.loglik < bd.loglik + 1e-3 && bg.φ != bd.φ

    gd = fit_gllvm(Yg; family = GLLVModels.Gamma(), K = 1)
    g1 = fit_gllvm(Yg; family = GLLVModels.Gamma(), K = 1, disp_group = ones(Int, p))
    g2 = fit_gllvm(Yg; family = GLLVModels.Gamma(), K = 1, disp_group = group)
    @test gd isa GLLVModels.GammaFit && gd.α isa Real
    @test g1 isa GLLVModels.GammaGroupedFit && length(g1.α) == 1
    @test isapprox(gd.α, g1.α[1]; rtol = 1e-3) && isapprox(gd.loglik, g1.loglik; atol = 1e-3)
    @test length(g2.α) == 2 && g2.loglik > g1.loglik + 1.0
end
