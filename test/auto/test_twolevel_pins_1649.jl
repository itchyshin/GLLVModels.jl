# refs #1649: a two-level fit remembers its loading pins. Without the record, AIC/BIC counted
# pinned loadings as free, the bootstrap routes refitted another model, the Wald routes
# inverted an information matrix with the pinned entries in it, and profile_retention
# compared single-pin refits with a constrained baseline.
using GLLVModels, Test, LinearAlgebra, Random

@testset "two-level fit keeps its loading pins" begin
    p, L, r = 6, 40, 4
    rng = MersenneTwister(1649)
    ind = repeat(1:L, inner = r)
    lb = [0.8, 0.6, -0.5, 0.4, 0.7, -0.3]
    LW = [0.9 0.0; 0.6 0.5; 0.4 0.7; 0.0 0.8; 0.0 0.6; 0.0 -0.5]
    B = lb * randn(rng, 1, L) .+ 0.5 .* randn(rng, p, L)
    Y = B[:, ind] .+ LW * randn(rng, 2, L * r) .+ 0.6 .* randn(rng, p, L * r)

    # Four zeros: one above the diagonal (structural) and three real pins.
    MW = fill(NaN, p, 2)
    MW[1, 2] = 0.0; MW[4, 1] = 0.0; MW[5, 1] = 0.0; MW[6, 1] = 0.0
    free = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 2)
    fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 2, lambda_constraint_W = MW)
    @test fit.lambda_constraint === nothing
    @test isequal(fit.lambda_constraint_W, MW)
    @test free.lambda_constraint === nothing && free.lambda_constraint_W === nothing

    # Hand count: between 6 loadings + 6 variances, within 6 + 5 loadings + 6 variances = 29.
    @test GLLVModels._nparams(free) == 29
    @test GLLVModels._nparams(fit) == 26
    @test aic(fit) ≈ -2 * fit.loglik + 2 * 26

    @test length(GLLVModels._twolevel_pinned_indices(fit)) == 3
    θ = GLLVModels._twolevel_theta_at_mle(fit)
    @test all(iszero, θ[GLLVModels._twolevel_pinned_indices(fit)])
    @test isempty(GLLVModels._twolevel_pinned_indices(free))

    # An all-free matrix and a structural zero alone pin nothing.
    M0 = fill(NaN, p, 2); M0[1, 2] = 0.0
    f0 = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 2, lambda_constraint_W = M0)
    @test GLLVModels._nparams(f0) == 29

    # bootstrap_Sigma_r: every refit gets the pins; an unpinned fit gets no extra keyword.
    seen = Any[]
    spy = (yb, g; kw...) -> (push!(seen, (; kw...)); fit)
    bootstrap_Sigma_r(fit; individual = ind, n_boot = 3, seed = 1, _refit = spy, progress = false)
    @test length(seen) == 3
    @test all(k -> isequal(k.lambda_constraint_W, MW) && k.lambda_constraint === nothing, seen)
    empty!(seen)
    bootstrap_Sigma_r(free; individual = ind, n_boot = 2, seed = 1, _refit = spy, progress = false)
    @test all(k -> !haskey(k, :lambda_constraint_W), seen)

    # repeatability_bootstrap_ci: the interval is that of refits made with the pins.
    ci = repeatability_bootstrap_ci(fit, ind; nsim = 6, seed = 3)
    rng3 = MersenneTwister(3)
    FB = GLLVModels._psd_sqrt_factor(fit.Σ_B); FW = GLLVModels._psd_sqrt_factor(fit.Σ_W)
    reps = Vector{Float64}[]
    for _ in 1:6
        ys = zeros(p, L * r)
        for g in 1:L
            b = FB * randn(rng3, p)
            for j in findall(==(g), ind)
                ys[:, j] = b .+ FW * randn(rng3, p)
            end
        end
        rf = fit_twolevel_gaussian(ys, ind; K_B = 1, K_W = 2, lambda_constraint_W = MW)
        rf.converged && push!(reps, repeatability(rf))
    end
    @test ci[1].n_boot == length(reps) >= 2
    for t in 1:p
        v = [x[t] for x in reps]
        @test ci[t].lower ≈ GLLVModels._derived_percentile(v, 0.025)
        @test ci[t].upper ≈ GLLVModels._derived_percentile(v, 0.975)
    end

    # Wald routes: the information of the free parameters only.
    codes = [findall(==(g), ind) for g in 1:L]
    Yc = Y .- sum(Y; dims = 2) ./ size(Y, 2)
    nll(x) = begin
        a, b, c, d = GLLVModels._twolevel_unpack(x, p, 1, 2)
        -GLLVModels._twolevel_loglik(Yc, codes, a, b, c, d; profile_mean = true)
    end
    H = GLLVModels.ForwardDiff.hessian(nll, θ)
    keep = setdiff(1:length(θ), GLLVModels._twolevel_pinned_indices(fit))
    @test length(keep) == 26
    V = inv(Symmetric(H[keep, keep]))
    w = repeatability_wald_ci(fit, Y, ind)
    for t in 1:p
        g = GLLVModels.ForwardDiff.gradient(
            x -> GLLVModels._repeatability_log_odds_packed(x, p, 1, 2, t), θ)[keep]
        @test w[t].se_transformed ≈ sqrt(g' * V * g) rtol = 1e-6
    end
    nums = GLLVModels._slc_twolevel_wald(fit, Y, ind, 0.30, :unit)
    if nums.hessian_pd
        J = GLLVModels.ForwardDiff.jacobian(
            x -> vec(GLLVModels._slc_twolevel_rho(x, p, 1, 2, ones(1, 1), :unit)), θ)[:, keep]
        @test vec(nums.se) ≈ sqrt.(diag(J * V * J')) rtol = 1e-6
    end

    # profile_retention needs the exploratory fit, at either level.
    for lv in (:unit, :unit_obs)
        @test_throws ArgumentError suggest_lambda_constraint(fit; level = lv,
            convention = :profile_retention, y = Y, individual = ind)
    end
end

# Unequal group sizes: the unconstrained fit profiles the trait mean by GLS. The pinned fit
# must maximise the same likelihood, or a likelihood ratio between the two is not one.
@testset "pinned two-level fit profiles the mean as the free fit does" begin
    rng = MersenneTwister(7)
    sizes = [1, 1, 2, 8, 1, 3, 9, 2, 1, 7, 2, 5, 1, 4, 6, 1, 2, 3, 8, 1]
    ind = reduce(vcat, [fill(g, s) for (g, s) in enumerate(sizes)])
    lb = [0.9, 0.7, -0.6]; lw = [0.5, -0.4, 0.3]
    B = lb * randn(rng, 1, 20) .+ 0.4 .* randn(rng, 3, 20)
    Y = B[:, ind] .+ lw * randn(rng, 1, length(ind)) .+ 0.5 .* randn(rng, 3, length(ind))
    M = fill(NaN, 3, 1); M[2, 1] = 0.0
    fit = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1, lambda_constraint = M)
    codes = [findall(==(g), ind) for g in 1:20]
    Yc = Y .- sum(Y; dims = 2) ./ size(Y, 2)
    ll(pm) = GLLVModels._twolevel_loglik(Yc, codes, fit.Λ_B, fit.σ²_B, fit.Λ_W, fit.σ²_W;
                                         profile_mean = pm)
    @test fit.loglik ≈ ll(true) atol = 1e-8
    @test ll(true) > ll(false) + 1e-6              # the two differ on these data
end

# The free fit restarts when a unique variance has collapsed on the log scale. The pinned fit
# must do the same, or 2(ll_free - ll_pinned) compares a restarted fit with one that was not.
@testset "pinned two-level fit is not left at a collapsed unique variance" begin
    # Started at σ²_B = 1e-14 the gradient in log σ²_B is about 0, so the first run cannot
    # leave the boundary. The between pin shifts every variance index in the reduced vector.
    rng = MersenneTwister(1675)
    p, L, r = 6, 150, 3
    ind = repeat(1:L, inner = r)
    lb = [0.7, 0.7, 0.7, 0.7, 0.7, 0.0]; lw = [0.5, -0.5, 0.5, -0.5, 0.5, -0.5]
    B = lb * randn(rng, 1, L) .+ sqrt(0.4) .* randn(rng, p, L)
    Y = B[:, ind] .+ lw * randn(rng, 1, L * r) .+ sqrt(0.3) .* randn(rng, p, L * r)
    M = fill(NaN, p, 1); M[6, 1] = 0.0
    ref = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1, lambda_constraint = M)
    low = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1, lambda_constraint = M,
                                σ²_B_init = 1e-14)
    @test all(>(0.05), low.σ²_B)                   # simulated value 0.4
    @test low.loglik >= ref.loglik - 1e-6
    @test low.Λ_B[6, 1] == 0.0                     # the pin survives the rerun

    # The data on which main's free fit stopped 0.44 low before its restart
    # (test_twolevel.jl), with one within loading pinned.
    rng = MersenneTwister(33)
    p, L, r = 4, 40, 3
    ind = repeat(1:L, inner = r)
    lb = [0.9, 0.7, 0.5, 0.4]; lw = [0.1, -0.2, -0.25, 0.15]
    sb = [0.01, 0.02, 0.01, 0.01]; sw = [0.3, 0.3, 0.35, 0.5]
    Y = zeros(p, L * r); c = 0
    for i in 1:L
        b = lb .* randn(rng) .+ sqrt.(sb) .* randn(rng, p)
        for _ in 1:r
            c += 1
            Y[:, c] = b .+ lw .* randn(rng) .+ sqrt.(sw) .* randn(rng, p)
        end
    end
    MW = fill(NaN, p, 1); MW[1, 1] = 0.0
    fitp(; kw...) = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1, lambda_constraint_W = MW, kw...)
    f = fitp()
    starts = ((0.05, 0.05), (0.9, 0.1), (0.1, 0.9), (0.01, 0.3), (0.3, 0.01))
    best = maximum(fitp(; σ²_B_init = a, σ²_W_init = b).loglik for (a, b) in starts)
    @test f.converged
    @test f.loglik >= best - 1e-6
end
