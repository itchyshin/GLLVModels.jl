# Standalone tests for the core070 E-cluster SE-machinery slice:
#   latent_score_sd, bootstrap_Sigma, tmbprofile_wrapper / profile_targets /
#   profile_phylo_signal.
#
# Run standalone:
#   julia --project=. test/test_se_machinery.jl
#
# Not wired into test/runtests.jl in this slice (that file is owned by a
# sibling agent) — see docs/dev-log/core070/se-machinery-slice-notes.md.

using Test
using Random
using LinearAlgebra
using GLLVModels
using Distributions: Poisson
import Distributions

@testset "core070 E-cluster: SE machinery" begin

    # -----------------------------------------------------------------
    # latent_score_sd — Gaussian closed-form path: exact identity vs a direct
    # dense computation via a DIFFERENT formula (Cov(z|y) = I - Λ'Σ_y⁻¹Λ,
    # the standard joint-Gaussian conditioning identity) than the one
    # `latent_score_sd` itself uses (M⁻¹, M = I + Λ'Ψ⁻¹Λ via Woodbury). Agreement
    # to ≤ 1e-10 is a genuine cross-check, not a tautology.
    # -----------------------------------------------------------------
    @testset "latent_score_sd Gaussian: exact vs direct dense (≤1e-10)" begin
        rng = MersenneTwister(1)
        p, n, K = 6, 200, 2
        Λtrue = randn(rng, p, K)
        σ_eps = 0.4
        z = randn(rng, n, K)
        y = Λtrue * z' .+ σ_eps .* randn(rng, p, n)

        fit = fit_gaussian_gllvm(y; K = K)
        sd = latent_score_sd(fit, y; rotate = false)
        @test size(sd) == (n, K)

        Λ = fit.pars.Λ
        Σy = sigma_y_site(fit)
        M_direct = I - Λ' * (Symmetric((Σy + Σy') / 2) \ Λ)   # Cov(z|y) directly, UNROTATED
        sd_direct = sqrt.(max.(diag(M_direct), 0.0))

        for s in 1:n
            @test isapprox(collect(sd[s, :]), sd_direct; atol = 1e-10, rtol = 1e-10)
        end
        # Every row identical (site-independent conditional covariance).
        for s in 2:n
            @test isapprox(collect(sd[s, :]), collect(sd[1, :]); atol = 1e-12)
        end
    end

    # -----------------------------------------------------------------
    # getREsd — deprecated name, forwards to latent_score_sd (maintainer
    # decision docs/dev-log/decisions/2026-09-01-maintainer-decisions-
    # round2-3.md #5). Assert both the depwarn fires and the numeric result
    # agrees exactly with a direct latent_score_sd call.
    # -----------------------------------------------------------------
    @testset "getREsd: deprecated forwarding to latent_score_sd" begin
        rng = MersenneTwister(1)
        p, n, K = 6, 200, 2
        Λtrue = randn(rng, p, K)
        σ_eps = 0.4
        z = randn(rng, n, K)
        y = Λtrue * z' .+ σ_eps .* randn(rng, p, n)

        fit = fit_gaussian_gllvm(y; K = K)
        direct = latent_score_sd(fit, y; rotate = false)
        forwarded = @test_deprecated getREsd(fit, y; rotate = false)
        @test forwarded == direct
    end

    # -----------------------------------------------------------------
    # latent_score_sd — rotate kwarg: DEFAULT must match getLV's default basis
    # (rotate=true, canonical SVD-rotated basis: diag(R'M⁻¹R)), not the
    # unrotated diag(M⁻¹) from the test above. rotate=false must still
    # give the unrotated identity (the sd from the previous testset).
    # -----------------------------------------------------------------
    @testset "latent_score_sd Gaussian: rotate kwarg matches getLV's default basis" begin
        rng = MersenneTwister(1)
        p, n, K = 6, 200, 2
        Λtrue = randn(rng, p, K)
        σ_eps = 0.4
        z = randn(rng, n, K)
        y = Λtrue * z' .+ σ_eps .* randn(rng, p, n)

        fit = fit_gaussian_gllvm(y; K = K)
        Λ = fit.pars.Λ
        Σy = sigma_y_site(fit)
        M_direct = I - Λ' * (Symmetric((Σy + Σy') / 2) \ Λ)
        sd_unrotated = sqrt.(max.(diag(M_direct), 0.0))

        R = GLLVModels._svd_rotation(Λ)
        M_rotated = Symmetric(R' * M_direct * R)
        sd_rotated = sqrt.(max.(diag(M_rotated), 0.0))
        @test !isapprox(sd_rotated, sd_unrotated; atol = 1e-8)  # sanity: rotation matters here

        sd_default = latent_score_sd(fit, y)
        sd_explicit_rotate = latent_score_sd(fit, y; rotate = true)
        sd_explicit_norotate = latent_score_sd(fit, y; rotate = false)

        for s in 1:n
            @test isapprox(collect(sd_default[s, :]), sd_rotated; atol = 1e-10, rtol = 1e-10)
            @test isapprox(collect(sd_explicit_rotate[s, :]), sd_rotated; atol = 1e-10, rtol = 1e-10)
            @test isapprox(collect(sd_explicit_norotate[s, :]), sd_unrotated; atol = 1e-10, rtol = 1e-10)
        end
    end

    # -----------------------------------------------------------------
    # latent_score_sd — Poisson dense-Laplace path: vs a direct per-site Hessian
    # inversion built from the textbook Poisson/log-link Fisher weight
    # W_t = μ_t (independent of `_laplace_re_precision_site`'s internals —
    # this recomputes μ and W from scratch with a hand-written formula).
    # -----------------------------------------------------------------
    @testset "latent_score_sd Poisson: vs direct per-site Hessian inversion" begin
        rng = MersenneTwister(2)
        p, n, K = 8, 60, 1
        Λtrue = 0.6 .* randn(rng, p, K)
        β_true = randn(rng, p) .* 0.3
        z = randn(rng, n, K)
        η = β_true .+ Λtrue * z'
        μ = exp.(η)
        Y = [rand(rng, Poisson(μ[t, s])) for t in 1:p, s in 1:n]

        fit = fit_poisson_gllvm(Y; K = K, iterations = 60)
        sd = latent_score_sd(fit, Y)
        @test size(sd) == (n, K)

        Λ̂ = fit.Λ
        β̂ = fit.β
        for s in 1:n
            ẑ = getLV(fit, Y; rotate = false)[s, :]
            ηhat = β̂ .+ Λ̂ * ẑ
            μhat = exp.(ηhat)
            W = μhat                                  # Poisson/log Fisher weight
            A = Λ̂' * Diagonal(W) * Λ̂ + I
            sd_direct = sqrt.(max.(diag(inv(Symmetric(A))), 0.0))
            @test isapprox(collect(sd[s, :]), sd_direct; atol = 1e-8, rtol = 1e-6)
        end
    end

    # -----------------------------------------------------------------
    # latent_score_sd — a fit made with an offset keeps it in `fit.offset`, and
    # `getLV(fit, Y)` uses it. The SDs must belong to those same modes: checked
    # against a hand-written per-site Hessian at η = β + offset + Λẑ. Before the
    # fix the stored offset was ignored (mode and curvature taken at η = β + Λz),
    # which put the SDs here off by a factor of 1.02 to 2.7.
    # -----------------------------------------------------------------
    @testset "latent_score_sd: an offset fit uses its stored training offset" begin
        rng = MersenneTwister(11)
        p, n, K = 5, 60, 1
        Λt = 0.6 .* randn(rng, p, K)
        z = randn(rng, n, K)
        off = repeat(reshape(log.(rand(rng, n) .* 20 .+ 1), 1, n), p, 1)
        η = 0.2 .+ Λt * z' .+ off
        Y = [rand(rng, Poisson(exp(η[t, s]))) for t in 1:p, s in 1:n]

        fit = fit_poisson_gllvm(Y; K = K, offset = off)
        @test fit.offset !== nothing
        sd = latent_score_sd(fit, Y)
        Z = getLV(fit, Y; rotate = false)
        sd_direct = similar(sd)
        for s in 1:n
            μhat = exp.(fit.β .+ off[:, s] .+ fit.Λ * Z[s, :])
            A = fit.Λ' * Diagonal(μhat) * fit.Λ + I       # Poisson/log weight W = μ
            sd_direct[s, :] = sqrt.(diag(inv(Symmetric(A))))
        end
        @test isapprox(sd, sd_direct; atol = 1e-8, rtol = 1e-6)
        @test sd == latent_score_sd(fit, Y; offset = off)
        # An explicit offset still wins over the stored one.
        @test !isapprox(latent_score_sd(fit, Y; offset = zeros(p, n)), sd; rtol = 1e-3)
        # New units need their own offset, as in getLV.
        @test_throws ArgumentError latent_score_sd(fit, Y[:, 1:10])
        @test latent_score_sd(fit, Y[:, 1:10]; offset = off[:, 1:10]) == sd[1:10, :]

        # The same rule on the NB2 and binomial methods.
        fit_nb = fit_nb_gllvm(Y; K = K, offset = off)
        @test fit_nb.offset !== nothing
        @test latent_score_sd(fit_nb, Y) == latent_score_sd(fit_nb, Y; offset = off)
        @test !isapprox(latent_score_sd(fit_nb, Y), latent_score_sd(fit_nb, Y; offset = zeros(p, n)); rtol = 1e-3)

        offb = repeat(reshape(1.5 .* randn(rng, n), 1, n), p, 1)
        Yb = [Int(rand(rng) < 1 / (1 + exp(-(0.1 + Λt[t, 1] * z[s, 1] + offb[t, s])))) for t in 1:p, s in 1:n]
        fit_b = fit_binomial_gllvm(Yb; K = K, offset = offb)
        @test fit_b.offset !== nothing
        @test latent_score_sd(fit_b, Yb) == latent_score_sd(fit_b, Yb; offset = offb)
        @test !isapprox(latent_score_sd(fit_b, Yb), latent_score_sd(fit_b, Yb; offset = zeros(p, n)); rtol = 1e-3)

        # A fit without an offset is unchanged.
        fit0 = fit_poisson_gllvm(Y; K = K)
        @test fit0.offset === nothing
        @test latent_score_sd(fit0, Y) == latent_score_sd(fit0, Y; offset = zeros(p, n))
    end

    # -----------------------------------------------------------------
    # Q-F5P2-2 (15 Dec 2026): the five Laplace families take `rotate`
    # (default true, as the Gaussian method and getLV).
    # -----------------------------------------------------------------
    @testset "latent_score_sd Laplace families: rotate keyword (default true), K = 2" begin
        rng = MersenneTwister(31)
        p, n, K = 8, 100, 2
        Λt = 0.7 .* randn(rng, p, K); βt = 0.3 .* randn(rng, p)
        η = βt .+ Λt * randn(rng, K, n)
        Yp = [rand(rng, Poisson(exp(η[t, s]))) for t in 1:p, s in 1:n]
        fp = fit_poisson_gllvm(Yp; K = K, iterations = 60)

        # Poisson: against a direct per-site Hessian inversion, rotated by R = rotation(fit).
        Rm = rotation(fp)
        sd_def = latent_score_sd(fp, Yp)
        sd_rot = latent_score_sd(fp, Yp; rotate = true)
        sd_unr = latent_score_sd(fp, Yp; rotate = false)
        @test sd_def == sd_rot
        @test !isapprox(sd_rot, sd_unr; rtol = 1e-3)
        for s in (1, 17, 60)
            z = getLV(fp, Yp; rotate = false)[s, :]
            W = exp.(fp.β .+ fp.Λ * z)
            A = fp.Λ' * Diagonal(W) * fp.Λ + I
            @test collect(sd_unr[s, :]) ≈ sqrt.(diag(inv(Symmetric(A)))) atol = 1e-8 rtol = 1e-6
            @test collect(sd_rot[s, :]) ≈ sqrt.(diag(Rm' * inv(Symmetric(A)) * Rm)) atol = 1e-8 rtol = 1e-6
        end

        # The other four: default is rotate = true, the unrotated call is still available, and
        # rotation leaves the total variance (trace) of each site unchanged.
        Yb = Int.(rand(rng, p, n) .< 1 ./ (1 .+ exp.(-η)))
        Yn = [rand(rng, Poisson(exp(η[t, s]) * rand(rng, Distributions.Gamma(4, 0.25)))) for t in 1:p, s in 1:n]
        Yg = [rand(rng, Distributions.Gamma(3.0, exp(η[t, s]) / 3.0)) for t in 1:p, s in 1:n]
        Ybe = [clamp(rand(rng, Distributions.Beta(5 / (1 + exp(-η[t, s])), 5 / (1 + exp(η[t, s])))), 1e-3, 1 - 1e-3) for t in 1:p, s in 1:n]
        for (fit, Y) in ((fit_binomial_gllvm(Yb; K = K), Yb), (fit_nb_gllvm(Yn; K = K), Yn),
                         (fit_gamma_gllvm(Yg; K = K), Yg), (fit_beta_gllvm(Ybe; K = K), Ybe))
            d = latent_score_sd(fit, Y)
            r = latent_score_sd(fit, Y; rotate = true)
            u = latent_score_sd(fit, Y; rotate = false)
            @test d == r
            @test !isapprox(r, u; rtol = 1e-3)
            @test vec(sum(abs2, r; dims = 2)) ≈ vec(sum(abs2, u; dims = 2)) rtol = 1e-8
        end
    end

    @testset "latent_score_sd Binomial: predictor-informed (X_lv) fit refuses (honest ArgumentError)" begin
        rng = MersenneTwister(21)
        p, n, K = 5, 60, 1
        Λtrue = 0.6 .* randn(rng, p, K)
        β_true = randn(rng, p) .* 0.2
        X_lv = randn(rng, n, 1)
        α_true = randn(rng, 1, K)
        z = randn(rng, n, K)
        η = β_true .+ Λtrue * (X_lv * α_true .+ z)'
        μ = 1.0 ./ (1.0 .+ exp.(-η))
        Y = [rand(rng) < μ[t, s] ? 1 : 0 for t in 1:p, s in 1:n]

        fit_lv = fit_binomial_gllvm(Y; K = K, X_lv = X_lv, iterations = 20)
        @test GLLVModels._has_lv_predictor(fit_lv)
        @test_throws ArgumentError latent_score_sd(fit_lv, Y)
    end

    @testset "latent_score_sd Poisson: AGHQ fit refuses (honest MethodError/ArgumentError)" begin
        rng = MersenneTwister(3)
        p, n, K = 5, 40, 1
        Λtrue = 0.5 .* randn(rng, p, K)
        β_true = randn(rng, p) .* 0.2
        z = randn(rng, n, K)
        η = β_true .+ Λtrue * z'
        μ = exp.(η)
        Y = [rand(rng, Poisson(μ[t, s])) for t in 1:p, s in 1:n]
        fit_aghq = fit_poisson_gllvm(Y; K = K, iterations = 5, aghq = 3)
        @test_throws ArgumentError latent_score_sd(fit_aghq, Y)
    end

    # -----------------------------------------------------------------
    # latent_score_sd — structural guards: refuse (honest ArgumentError) rather than
    # silently returning a wrong "EXACT" answer for fits the closed-form
    # identity does not cover (phylo block, K_W tier, masked Gaussian-record).
    # -----------------------------------------------------------------
    @testset "latent_score_sd Gaussian: structural guards refuse phylo / K_W / masked-record fits" begin
        rng = MersenneTwister(9)
        p, n, K = 4, 100, 1
        Λtrue = randn(rng, p, K)
        σ_eps = 0.4

        # K_W tier.
        Λ_W_true = 0.3 .* randn(rng, p, 1)
        z = randn(rng, n, K)
        w = randn(rng, n, 1)
        y_w = Λtrue * z' .+ Λ_W_true * w' .+ σ_eps .* randn(rng, p, n)
        fit_w = fit_gaussian_gllvm(y_w; K = K, K_W = 1)
        @test fit_w.model.K_W > 0
        @test_throws ArgumentError latent_score_sd(fit_w, y_w)

        # Phylogenetic block (has_phy_unique).
        Σ_phy = Matrix{Float64}(I, p, p)
        σ_phy_true = fill(0.3, p)
        φ = randn(rng, p)
        y_phy = Λtrue * z' .+ σ_eps .* randn(rng, p, n) .+ σ_phy_true .* φ
        fit_phy = fit_gaussian_gllvm(y_phy; K = K, has_phy_unique = true, Σ_phy = Σ_phy)
        @test fit_phy.model.has_phy_unique
        @test_throws ArgumentError latent_score_sd(fit_phy, y_phy)

        # Masked Gaussian-record fit.
        y_plain = Λtrue * z' .+ σ_eps .* randn(rng, p, n)
        mask = trues(p, n)
        mask[1, 1] = false
        fit_masked = fit_gaussian_gllvm(y_plain; K = K, aghq = 3, mask = mask)
        @test GLLVModels._has_gaussian_record(fit_masked)
        @test_throws ArgumentError latent_score_sd(fit_masked, y_plain)
    end

    # -----------------------------------------------------------------
    # bootstrap_Sigma — thin driver vs the existing bootstrap CI machinery
    # on the SAME seed: the entrywise `bootstrap_Sigma` result must agree
    # with a direct `bootstrap_ci_derived` call on the same entry.
    # -----------------------------------------------------------------
    @testset "bootstrap_Sigma matches bootstrap_ci_derived (same seed)" begin
        rng = MersenneTwister(4)
        p, n, K = 3, 150, 1
        Λtrue = randn(rng, p, K)
        σ_eps = 0.5
        z = randn(rng, n, K)
        y = Λtrue * z' .+ σ_eps .* randn(rng, p, n)

        fit = fit_gaussian_gllvm(y; K = K)
        tab = bootstrap_Sigma(fit; n_boot = 40, seed = 7, y = y)
        @test length(tab.i) == div(p * (p + 1), 2)

        ref = GLLVModels.bootstrap_ci_derived(fit, fb -> sigma_y_site(fb)[1, 1];
                                         n_boot = 40, seed = 7, y = y)
        k = findfirst(t -> tab.i[t] == 1 && tab.j[t] == 1, eachindex(tab.i))
        @test tab.estimate[k] ≈ ref.estimate
        @test isequal(tab.lower[k], ref.lower)
        @test isequal(tab.upper[k], ref.upper)
        @test tab.n_converged[k] == ref.n_converged

        @test_throws ArgumentError bootstrap_Sigma(fit; level = :unit_obs, y = y)
    end

    # -----------------------------------------------------------------
    # tmbprofile_wrapper / profile_targets / profile_phylo_signal —
    # curve monotone-in-|θ−θ̂| near the optimum, and endpoints agree
    # with the existing `profile_ci`.
    # -----------------------------------------------------------------
    @testset "tmbprofile_wrapper: curve + bounds agree with profile_ci" begin
        rng = MersenneTwister(5)
        p, n, K = 4, 120, 1
        Λtrue = randn(rng, p, K)
        σ_eps = 0.4
        z = randn(rng, n, K)
        y = Λtrue * z' .+ σ_eps .* randn(rng, p, n)

        fit = fit_gaussian_gllvm(y; K = K)
        curve = tmbprofile_wrapper(fit, "sigma_eps"; y = y, max_expand = 12)
        bound = profile_ci(fit, "sigma_eps"; y = y, max_expand = 12)

        @test curve.lower === bound.lower || isapprox(curve.lower, bound.lower; atol = 1e-8)
        @test curve.upper === bound.upper || isapprox(curve.upper, bound.upper; atol = 1e-8)
        @test curve.method == bound.method
        @test length(curve.theta) == length(curve.nll)
        @test issorted(curve.theta)

        # nll must be non-increasing as theta -> theta_hat from either side
        # (monotone-in-|θ−θ̂| near the optimum): the point closest to
        # theta_hat on each side has the smallest nll among that side's
        # points.
        # estimate is on the scale of lower/upper (natural for sigma_eps,
        # card Q-E3); theta stays on the working (log) scale.
        i_eps = GLLVModels._profile_parm_index(fit, "sigma_eps")
        θ̂_eps = fit.pars.θ_packed[i_eps]
        @test curve.estimate == exp(θ̂_eps)
        @test curve.lower < curve.estimate < curve.upper
        ihat = findfirst(==(θ̂_eps), curve.theta)
        @test ihat !== nothing
        left = [(curve.theta[k], curve.nll[k]) for k in 1:ihat]
        right = [(curve.theta[k], curve.nll[k]) for k in ihat:length(curve.theta)]
        if length(left) > 1
            # sorted ascending in theta already; nll should be
            # non-increasing walking toward theta_hat (i.e. non-decreasing
            # walking AWAY from theta_hat, from left to right up to ihat).
            for k in 1:(length(left) - 1)
                @test left[k][2] >= left[k + 1][2] - 1e-6
            end
        end
        if length(right) > 1
            for k in 1:(length(right) - 1)
                @test right[k][2] <= right[k + 1][2] + 1e-6
            end
        end
    end

    @testset "tmbprofile_wrapper: estimate scale follows the bounds (Q-E3)" begin
        rng = MersenneTwister(5)
        p, n, K = 4, 120, 1
        Λtrue = randn(rng, p, K)
        z = randn(rng, n, K)
        y = Λtrue * z' .+ 0.4 .* randn(rng, p, n) .+ [1.0, -0.5, 0.3, 2.0]
        fit = fit_gaussian_gllvm(y; K = K)
        names, kinds = GLLVModels._profile_all_term_names(fit)
        i_lin = findfirst(==(:linear), kinds)
        @test i_lin !== nothing
        c = tmbprofile_wrapper(fit, i_lin; y = y, max_expand = 12)
        @test c.estimate == fit.pars.θ_packed[i_lin]
        @test c.lower < c.estimate < c.upper
        @test c.estimate in c.theta
    end

    @testset "tmbprofile_wrapper: estimate inside [lower, upper] for every term kind (Q-E3)" begin
        # :linear terms (beta, Lambda_B, sigma_phy) keep the packed value. (sigma_B / sigma_W are
        # the other :log_sd terms but are not identified with one observation per unit, so their
        # profile lower bound is NaN; sigma_eps above covers the :log_sd branch.)
        rng = MersenneTwister(11)
        p, n = 4, 120
        X = randn(rng, p, n, 1)
        z = randn(rng, n)
        y = 0.8 .* [1.0, 0.6, -0.4, 0.5] .* z' .+ 0.5 .* X[:, :, 1] .+ 0.4 .* randn(rng, p, n)
        fit = fit_gaussian_gllvm(y; K = 1, X = X, has_diag = true)
        names, kinds = GLLVModels._profile_all_term_names(fit)
        for nm in ("beta[1]", "Lambda_B[2,1]")
            i = findfirst(==(nm), names)
            @test i !== nothing
            c = tmbprofile_wrapper(fit, i; y = y, X = X, max_expand = 12)
            θ̂ = fit.pars.θ_packed[i]
            @test c.estimate == (kinds[i] === :log_sd ? exp(θ̂) : θ̂)
            @test c.lower <= c.estimate <= c.upper
            @test θ̂ in c.theta
        end
        # string selector forwards to the same curve
        i_l = findfirst(==("Lambda_B[2,1]"), names)
        @test tmbprofile_wrapper(fit, "Lambda_B[2,1]"; y = y, X = X, max_expand = 12).estimate ==
              fit.pars.θ_packed[i_l]

        # sigma_phy uses an identity (signed) link: :linear, estimate stays packed
        Σ_phy = Matrix{Float64}(I, p, p)
        yp = 0.8 .* [1.0, 0.6, -0.4, 0.5] .* z' .+ 0.4 .* randn(rng, p, n) .+ 0.3 .* randn(rng, p)
        fit_phy = fit_gaussian_gllvm(yp; K = 1, has_phy_unique = true, Σ_phy = Σ_phy)
        nm_p, kd_p = GLLVModels._profile_all_term_names(fit_phy)
        i_p = findfirst(==("sigma_phy[1]"), nm_p)
        @test kd_p[i_p] === :linear
        cp = tmbprofile_wrapper(fit_phy, i_p; y = yp, Σ_phy = Σ_phy, max_expand = 12)
        @test cp.estimate == fit_phy.pars.θ_packed[i_p]
        @test cp.lower <= cp.estimate <= cp.upper
    end

    @testset "tmbprofile_wrapper refuses masked/AGHQ Gaussian-record fits (no mixed surfaces)" begin
        rng = MersenneTwister(3)
        p, n, K = 4, 100, 1
        Λtrue = randn(rng, p, K)
        σ_eps = 0.4
        z = randn(rng, K, n)
        y = Λtrue * z .+ σ_eps .* randn(rng, p, n)
        mask = trues(p, n); mask[1, 1] = false
        fit_masked = fit_gaussian_gllvm(y; K = K, aghq = 3, mask = mask)
        @test GLLVModels._has_gaussian_record(fit_masked)
        @test_throws ArgumentError tmbprofile_wrapper(fit_masked, "sigma_eps"; y = y)
        @test_throws ArgumentError tmbprofile_wrapper(fit_masked, 1; y = y)
    end

    @testset "profile_curve_targets batches tmbprofile_wrapper (+ deprecated shim)" begin
        rng = MersenneTwister(6)
        p, n, K = 3, 100, 1
        Λtrue = randn(rng, p, K)
        σ_eps = 0.4
        z = randn(rng, n, K)
        y = Λtrue * z' .+ σ_eps .* randn(rng, p, n)
        fit = fit_gaussian_gllvm(y; K = K)

        @test_deprecated GLLVModels.profile_targets(fit, ["sigma_eps"]; y = y, max_expand = 10)
        out = profile_curve_targets(fit, ["sigma_eps"]; y = y, max_expand = 10)
        @test haskey(out, "sigma_eps")
        direct = tmbprofile_wrapper(fit, "sigma_eps"; y = y, max_expand = 10)
        @test out["sigma_eps"].lower === direct.lower ||
              isapprox(out["sigma_eps"].lower, direct.lower; atol = 1e-8)
    end

    @testset "profile_phylo_signal: scoped to sigma_phy[t], requires has_phy_unique" begin
        rng = MersenneTwister(7)
        p, n, K = 4, 80, 1
        # Non-phylo fit: must refuse.
        Λtrue = randn(rng, p, K)
        σ_eps = 0.4
        z = randn(rng, n, K)
        y = Λtrue * z' .+ σ_eps .* randn(rng, p, n)
        fit_nophy = fit_gaussian_gllvm(y; K = K)
        @test_throws ArgumentError profile_phylo_signal(fit_nophy, 1; y = y)

        # Phylo (has_phy_unique) fit: succeeds and matches the equivalent
        # tmbprofile_wrapper("sigma_phy[t]") call.
        Σ_phy = Matrix{Float64}(I, p, p)
        σ_phy_true = fill(0.3, p)
        φ = Σ_phy * randn(rng, p)
        y2 = Λtrue * z' .+ σ_eps .* randn(rng, p, n)
        y2 .+= σ_phy_true .* φ
        fit_phy = fit_gaussian_gllvm(y2; K = K, has_phy_unique = true, Σ_phy = Σ_phy)
        curve = profile_phylo_signal(fit_phy, 1; y = y2, Σ_phy = Σ_phy, max_expand = 10)
        direct = tmbprofile_wrapper(fit_phy, "sigma_phy[1]"; y = y2, Σ_phy = Σ_phy, max_expand = 10)
        @test curve.lower === direct.lower || isapprox(curve.lower, direct.lower; atol = 1e-8)
        @test curve.estimate == direct.estimate

        @test_throws ArgumentError profile_phylo_signal(fit_phy, p + 1; y = y2, Σ_phy = Σ_phy)
    end
end
