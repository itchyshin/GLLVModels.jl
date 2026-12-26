using Test
using Random
using LinearAlgebra
using Distributions
using GLLVModels

# Numeric twin for the 16 Dec 2026 scorecard rows that were NOT_RUN
# (docs/dev-log/parity-scorecard/scorecard-2026-12-16.csv, refs #1649):
#   ext_extract_Omega — multi-source phylo + unit Gaussian fit
#   ext_profile_phylo_signal — phylogenetic fit with unique variance (Ψ = σ_phy)
#
# The phylogenetic block in the Gaussian marginal is
#   B = (Λ_phy_aug Λ_phy_aug') .* Σ_phy
# (src/likelihood.jl). H² from extract_phylo_signal / profile_ci_phylo_signal
# is that block's diagonal over (that diagonal + sigma_y_site). There is no
# separate Pagel-λ parameter on these methods; the bounded signal ratio is H².

const _CHI2_95 = quantile(Chisq(1), 0.95)
# Root finding stops at tol_x = 1e-4. The drop is the χ² cutoff for an
# interior root, and at or below that cutoff when the root is clamped to a
# support edge.
const _CHI2_ATOL = 0.08

function _species_covariance(scales, rho)
    p = length(scales)
    C = fill(Float64(rho), p, p)
    for i in 1:p
        C[i, i] = 1.0
    end
    s = collect(Float64, scales)
    Σ = (s * s') .* C
    return Matrix((Σ + Σ') ./ 2)
end

function _simulate_shared_phylo(rng, Σ_phy; n, Λ_B, Λ_phy = nothing, σ_phy = nothing, σ_eps)
    p = size(Σ_phy, 1)
    y = Λ_B * randn(rng, size(Λ_B, 2), n) .+ σ_eps .* randn(rng, p, n)
    Λaug = if Λ_phy !== nothing && σ_phy !== nothing
        hcat(Λ_phy, reshape(collect(Float64, σ_phy), p, 1))
    elseif Λ_phy !== nothing
        Λ_phy
    else
        reshape(collect(Float64, σ_phy), p, 1)
    end
    B = (Λaug * Λaug') .* Σ_phy
    B = Matrix((B + B') ./ 2)
    # A rank-deficient phylogenetic Gram is PSD; jitter only the simulation draw.
    u = cholesky(Symmetric(B + 1e-10 * I)).L * randn(rng, p)
    return y .+ u
end

function _fitted_phy_block(fit, Σ_phy)
    p = fit.model.p
    Λaug = if fit.pars.Λ_phy !== nothing && fit.pars.σ_phy !== nothing
        hcat(fit.pars.Λ_phy, reshape(collect(Float64, fit.pars.σ_phy), p, 1))
    elseif fit.pars.Λ_phy !== nothing
        fit.pars.Λ_phy
    else
        reshape(collect(Float64, fit.pars.σ_phy), p, 1)
    end
    return (Λaug * Λaug') .* Σ_phy
end

function _assert_omega_structure(Ω, p)
    @test Ω isa Matrix{Float64}
    @test size(Ω) == (p, p)
    @test all(isfinite, Ω)
    @test Ω ≈ transpose(Ω) atol = 1e-10
    @test eigmin(Symmetric(Ω)) ≥ -1e-8
end

function _profile_unimodal(theta, nll, estimate)
    @test length(theta) == length(nll)
    @test length(theta) ≥ 3
    @test all(isfinite, theta)
    @test all(isfinite, nll)
    @test issorted(theta)
    ihat = argmin(abs.(theta .- estimate))
    @test theta[ihat] ≈ estimate atol = 1e-8
    @test nll[ihat] ≈ minimum(nll) atol = 1e-6
    # Adjacent steps are a full profile step apart, so a 1e-3 wobble is
    # optimiser noise, not a second mode (the χ² rise is O(1)).
    for i in 1:(ihat - 1)
        @test nll[i] + 1e-3 ≥ nll[i + 1]
    end
    for i in ihat:(length(nll) - 1)
        @test nll[i + 1] + 1e-3 ≥ nll[i]
    end
end

# `on_edge` is true when the reported endpoint was clamped to a support
# boundary, so the likelihood-ratio drop stays at or below the χ² cutoff
# instead of landing on it.
function _assert_lrt_drop(D; on_edge::Bool)
    @test isfinite(D)
    if on_edge
        @test D ≤ _CHI2_95 + _CHI2_ATOL
    else
        @test D ≈ _CHI2_95 atol = _CHI2_ATOL
    end
end

@testset "parity: extract_Omega and phylogenetic-signal profiles" begin
    @testset "method ambiguities on the four surfaces" begin
        touched = (:extract_Omega, :profile_phylo_signal,
                   :profile_ci_phylo_signal, :profile_ci_total_variance)
        ambs = detect_ambiguities(GLLVModels)
        hit = filter(ambs) do (a, b)
            a.name in touched || b.name in touched
        end
        @test isempty(hit)
    end

    @testset "ext_extract_Omega: phylo unique + unit" begin
        rng = MersenneTwister(164901)
        p, n = 3, 64
        scales = [1.35, 0.75, 1.15]
        Σ_phy = _species_covariance(scales, 0.4)
        @test isposdef(Σ_phy)
        @test any(abs.(diag(Σ_phy) .- 1) .> 0.2)
        Λ_B = reshape([0.65, 0.4, 0.55], p, 1)
        σ_phy = [0.7, 0.9, 0.5]
        σ_eps = 0.4
        y = _simulate_shared_phylo(rng, Σ_phy; n = n, Λ_B = Λ_B,
                                   σ_phy = σ_phy, σ_eps = σ_eps)
        fit = fit_gaussian_gllvm(y; K = 1, has_phy_unique = true, Σ_phy = Σ_phy)
        @test fit.model.has_phy_unique
        @test fit.model.K == 1
        @test isfinite(fit.logLik)
        @test fit.pars.σ_phy !== nothing

        B = _fitted_phy_block(fit, Σ_phy)
        ΛΛ = fit.pars.Λ * fit.pars.Λ'
        Σ_site = GLLVModels.sigma_y_site(fit)
        Ω = extract_Omega(fit; Σ_phy = Σ_phy)
        Ω_total = extract_Omega(fit; level = :total, Σ_phy = Σ_phy)
        Ω_gram = extract_Omega(fit)  # Σ_phy omitted: loading Gram, not B

        _assert_omega_structure(Ω, p)
        _assert_omega_structure(Ω_total, p)
        @test Ω ≈ ΛΛ .+ B atol = 1e-10
        @test !(Ω_gram ≈ Ω)  # non-unit diag(Σ_phy) must change the block
        # :total folds σ_eps² into the unit/obs sum; :auto does not.
        @test Ω_total ≈ Σ_site .+ B atol = 1e-10
        @test Ω ≈ Ω_total .- (fit.pars.σ_eps^2) .* Matrix(I, p, p) atol = 1e-10
        @test diag(Ω_total) ≈ diag(Σ_site) .+ diag(B) atol = 1e-10

        H = extract_phylo_signal(fit; Σ_phy = Σ_phy)
        @test H isa Vector{Float64}
        @test length(H) == p
        for t in 1:p
            @test 0.0 ≤ H[t] ≤ 1.0
            denom = B[t, t] + Σ_site[t, t]
            @test H[t] ≈ B[t, t] / denom rtol = 1e-10
            # Ω's diagonal is the unit loading plus B; residual sits outside :auto.
            @test H[t] ≈ B[t, t] / (Ω[t, t] + fit.pars.σ_eps^2) rtol = 1e-10
        end

        @test_throws ArgumentError extract_Omega(fit; level = :phy)
        @test_throws DimensionMismatch extract_Omega(fit; Σ_phy = ones(2, 2))

        # No phylogenetic tier: Σ_phy is ignored and Ω is the unit loading Gram.
        y0 = Λ_B * randn(rng, 1, n) .+ σ_eps .* randn(rng, p, n)
        fit0 = fit_gaussian_gllvm(y0; K = 1)
        Ω0 = extract_Omega(fit0; Σ_phy = Σ_phy)
        _assert_omega_structure(Ω0, p)
        @test Ω0 ≈ fit0.pars.Λ * fit0.pars.Λ' atol = 1e-10
        @test all(isnan, extract_phylo_signal(fit0; Σ_phy = Σ_phy))
    end

    @testset "ext_extract_Omega: reduced-rank phylo + unit" begin
        rng = MersenneTwister(164902)
        p, n = 3, 48
        Σ_phy = _species_covariance([1.2, 0.85, 1.05], 0.25)
        Λ_B = reshape([0.5, 0.35, 0.6], p, 1)
        Λ_phy = reshape([0.8, 0.45, 0.3], p, 1)
        y = _simulate_shared_phylo(rng, Σ_phy; n = n, Λ_B = Λ_B,
                                   Λ_phy = Λ_phy, σ_eps = 0.35)
        fit = fit_gaussian_gllvm(y; K = 1, K_phy = 1, Σ_phy = Σ_phy)
        @test fit.model.K_phy == 1
        @test !fit.model.has_phy_unique
        @test fit.pars.Λ_phy !== nothing
        @test fit.pars.σ_phy === nothing
        B = _fitted_phy_block(fit, Σ_phy)
        Ω = extract_Omega(fit; Σ_phy = Σ_phy)
        _assert_omega_structure(Ω, p)
        @test Ω ≈ fit.pars.Λ * fit.pars.Λ' .+ B atol = 1e-10
        @test extract_Omega(fit; level = :total, Σ_phy = Σ_phy) ≈
              GLLVModels.sigma_y_site(fit) .+ B atol = 1e-10
        H = extract_phylo_signal(fit; Σ_phy = Σ_phy)
        Σ_site = GLLVModels.sigma_y_site(fit)
        @test H ≈ [B[t, t] / (B[t, t] + Σ_site[t, t]) for t in 1:p] rtol = 1e-10
    end

    @testset "ext_profile_phylo_signal: interior unique-variance fit" begin
        rng = MersenneTwister(164903)
        p, n, t = 3, 72, 1
        Σ_phy = _species_covariance([1.1, 0.9, 1.25], 0.3)
        Λ_B = reshape([0.45, 0.5, 0.35], p, 1)
        σ_phy = [0.85, 0.7, 0.6]
        σ_eps = 0.45
        y = _simulate_shared_phylo(rng, Σ_phy; n = n, Λ_B = Λ_B,
                                   σ_phy = σ_phy, σ_eps = σ_eps)
        fit = fit_gaussian_gllvm(y; K = 1, has_phy_unique = true, Σ_phy = Σ_phy)
        @test isfinite(fit.logLik)
        @test fit.pars.σ_phy !== nothing

        curve = profile_phylo_signal(fit, t; y = y, Σ_phy = Σ_phy,
                                     max_expand = 8, max_bisect = 16)
        @test hasproperty(curve, :theta) && hasproperty(curve, :nll)
        @test hasproperty(curve, :estimate) && hasproperty(curve, :lower)
        @test hasproperty(curve, :upper) && hasproperty(curve, :method)
        @test curve.estimate ≈ fit.pars.σ_phy[t] rtol = 1e-10
        @test curve.lower ≤ curve.estimate ≤ curve.upper
        @test curve.method === :profile
        _profile_unimodal(curve.theta, curve.nll, curve.estimate)
        ihat = argmin(abs.(curve.theta .- curve.estimate))
        @test curve.nll[ihat] ≈ -fit.logLik atol = 1e-7

        idx = GLLVModels._profile_parm_index(fit, "sigma_phy[$t]")
        for endpoint in (curve.lower, curve.upper)
            ll_c, ok, _ = GLLVModels._profile_refit_with_fixed(
                fit, idx, endpoint, y, nothing, Σ_phy)
            @test ok
            _assert_lrt_drop(2 * (fit.logLik - ll_c); on_edge = false)
        end

        # H² profile. sigma_phy is signed, so its CI is not forced into [0, 1];
        # the phylogenetic-signal ratio is.
        ci = profile_ci_phylo_signal(fit, t; y = y, Σ_phy = Σ_phy,
                                     max_expand = 10, max_bisect = 16)
        @test hasproperty(ci, :lower) && hasproperty(ci, :upper)
        @test hasproperty(ci, :estimate) && hasproperty(ci, :method)
        @test hasproperty(ci, :boundary)
        H = extract_phylo_signal(fit; Σ_phy = Σ_phy)
        @test ci.estimate ≈ H[t] rtol = 1e-10
        @test 0.0 ≤ ci.estimate ≤ 1.0
        @test ci.method === :profile
        @test 0.0 ≤ ci.lower ≤ ci.estimate ≤ ci.upper ≤ 1.0
        spec = GLLVModels._derived_spec(fit)
        fH = GLLVModels._make_phylo_signal_closure(spec, t; diag_Σphy = diag(Σ_phy))
        for endpoint in (ci.lower, ci.upper)
            on_edge = endpoint ≤ 0.0 || endpoint ≥ 1.0
            ll_c, ok, _, g = GLLVModels._derived_refit_with_fixed(
                fit, fH, endpoint, y, nothing, Σ_phy)
            @test ok
            @test g ≈ endpoint atol = 1e-3
            _assert_lrt_drop(2 * (fit.logLik - ll_c); on_edge = on_edge)
            on_edge && @test ci.boundary
        end

        tv = profile_ci_total_variance(fit, t; y = y, Σ_phy = Σ_phy,
                                       max_expand = 10, max_bisect = 16)
        Σ_site = GLLVModels.sigma_y_site(fit)
        @test hasproperty(tv, :boundary)
        @test tv.estimate ≈ Σ_site[t, t] rtol = 1e-10
        @test tv.estimate > 0
        @test tv.method === :profile
        @test 0.0 ≤ tv.lower ≤ tv.estimate ≤ tv.upper
        @test isfinite(tv.upper)
        ftv = GLLVModels._make_total_variance_closure(spec, t)
        for (endpoint, on_edge) in ((tv.lower, tv.lower ≤ 0.0), (tv.upper, false))
            ll_c, ok, _, g = GLLVModels._derived_refit_with_fixed(
                fit, ftv, endpoint, y, nothing, Σ_phy)
            @test ok
            @test g ≈ endpoint atol = 1e-3
            _assert_lrt_drop(2 * (fit.logLik - ll_c); on_edge = on_edge)
        end

        @test_throws ArgumentError profile_phylo_signal(fit, 0; y = y, Σ_phy = Σ_phy)
        @test_throws ArgumentError profile_phylo_signal(fit, p + 1; y = y, Σ_phy = Σ_phy)
        @test_throws ArgumentError profile_ci_phylo_signal(fit, p + 1; y = y, Σ_phy = Σ_phy)
        @test_throws ArgumentError profile_ci_total_variance(fit, 0; y = y, Σ_phy = Σ_phy)

        y_plain = Λ_B * randn(rng, 1, n) .+ σ_eps .* randn(rng, p, n)
        fit_plain = fit_gaussian_gllvm(y_plain; K = 1)
        @test_throws ArgumentError profile_phylo_signal(fit_plain, 1; y = y_plain)
        @test_throws ArgumentError profile_ci_phylo_signal(fit_plain, 1; y = y_plain, Σ_phy = Σ_phy)
    end

    @testset "ext_profile_phylo_signal: near-zero and near-one H²" begin
        # Near the boundary the interval may clamp to 0 or 1. That must stay
        # inside [0, 1], keep lower ≤ estimate ≤ upper, and the likelihood
        # ratio at a clamped edge must not exceed the χ² cutoff.
        function _bound_case(seed, σ_phy, σ_eps, Λ_scale)
            rng = MersenneTwister(seed)
            p, n = 3, 40
            Σ_phy = _species_covariance([1.05, 0.95, 1.1], 0.2)
            Λ_B = fill(Λ_scale, p, 1)
            y = _simulate_shared_phylo(rng, Σ_phy; n = n, Λ_B = Λ_B,
                                       σ_phy = fill(σ_phy, p), σ_eps = σ_eps)
            fit = fit_gaussian_gllvm(y; K = 1, has_phy_unique = true, Σ_phy = Σ_phy)
            ci = profile_ci_phylo_signal(fit, 1; y = y, Σ_phy = Σ_phy,
                                         max_expand = 8, max_bisect = 12)
            return fit, Σ_phy, y, ci
        end

        # When the deviance at a support edge is still at or below the χ²
        # cutoff, the reported bound is that edge and `boundary` is set.
        # When the edge is already past the cutoff, the bound stays interior
        # and the drop at the reported endpoint matches the cutoff.
        function _edge_contract(fit, y, Σ_phy, ci, edge)
            spec = GLLVModels._derived_spec(fit)
            f = GLLVModels._make_phylo_signal_closure(spec, 1; diag_Σphy = diag(Σ_phy))
            ll_e, ok_e, _, g_e = GLLVModels._derived_refit_with_fixed(
                fit, f, edge, y, nothing, Σ_phy)
            @test ok_e
            @test g_e ≈ edge atol = 1e-3
            D_edge = 2 * (fit.logLik - ll_e)
            @test isfinite(D_edge)
            reported = edge == 0.0 ? ci.lower : ci.upper
            if D_edge ≤ _CHI2_95 + _CHI2_ATOL
                @test reported == edge
                @test ci.boundary
            else
                @test edge == 0.0 ? reported > 0.0 : reported < 1.0
                ll_c, ok_c, _, g_c = GLLVModels._derived_refit_with_fixed(
                    fit, f, reported, y, nothing, Σ_phy)
                @test ok_c
                @test g_c ≈ reported atol = 1e-3
                _assert_lrt_drop(2 * (fit.logLik - ll_c); on_edge = false)
            end
        end

        fit_lo, Σ_lo, y_lo, ci_lo = _bound_case(164904, 0.04, 1.1, 0.25)
        @test 0.0 ≤ ci_lo.estimate ≤ 1.0
        @test ci_lo.estimate < 0.25
        @test all(isfinite, (ci_lo.lower, ci_lo.upper))
        @test 0.0 ≤ ci_lo.lower ≤ ci_lo.estimate ≤ ci_lo.upper ≤ 1.0
        @test ci_lo.method === :profile || ci_lo.method === :partial
        _edge_contract(fit_lo, y_lo, Σ_lo, ci_lo, 0.0)

        tv_lo = profile_ci_total_variance(fit_lo, 1; y = y_lo, Σ_phy = Σ_lo,
                                          max_expand = 8, max_bisect = 12)
        @test tv_lo.estimate ≈ GLLVModels.sigma_y_site(fit_lo)[1, 1] rtol = 1e-10
        @test tv_lo.lower ≥ 0.0
        if isfinite(tv_lo.lower) && isfinite(tv_lo.upper)
            @test tv_lo.lower ≤ tv_lo.estimate ≤ tv_lo.upper
        end

        fit_hi, Σ_hi, y_hi, ci_hi = _bound_case(164905, 3.5, 0.08, 0.05)
        @test 0.0 ≤ ci_hi.estimate ≤ 1.0
        @test ci_hi.estimate > 0.75
        @test all(isfinite, (ci_hi.lower, ci_hi.upper))
        @test 0.0 ≤ ci_hi.lower ≤ ci_hi.estimate ≤ ci_hi.upper ≤ 1.0
        @test ci_hi.method === :profile || ci_hi.method === :partial
        _edge_contract(fit_hi, y_hi, Σ_hi, ci_hi, 1.0)

        # The curve on a near-zero σ_phy must still be finite and peak at the MLE.
        curve_lo = profile_phylo_signal(fit_lo, 1; y = y_lo, Σ_phy = Σ_lo,
                                        max_expand = 6, max_bisect = 10)
        @test all(isfinite, curve_lo.theta) && all(isfinite, curve_lo.nll)
        @test curve_lo.estimate ≈ fit_lo.pars.σ_phy[1] rtol = 1e-8 atol = 1e-8
        @test curve_lo.lower ≤ curve_lo.estimate ≤ curve_lo.upper
        _profile_unimodal(curve_lo.theta, curve_lo.nll, curve_lo.estimate)
    end
end
