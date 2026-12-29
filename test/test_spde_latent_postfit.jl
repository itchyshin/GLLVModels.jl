using GLLVModels, Test, LinearAlgebra, SparseArrays, Random
using Distributions: Poisson

# Build a regular triangulated grid over [0, L]² (identical to test_spde_latent.jl).
function _grid_mesh_pf(m, L)
    xs = range(0.0, L; length = m)
    N = m * m
    nodes = Matrix{Float64}(undef, N, 2)
    nodeid(i, j) = (j - 1) * m + i
    for j in 1:m, i in 1:m
        nodes[nodeid(i, j), 1] = xs[i]
        nodes[nodeid(i, j), 2] = xs[j]
    end
    tris = Matrix{Int}(undef, 2 * (m - 1) * (m - 1), 3)
    t = 0
    for j in 1:(m - 1), i in 1:(m - 1)
        a = nodeid(i, j); b = nodeid(i + 1, j)
        c = nodeid(i, j + 1); d = nodeid(i + 1, j + 1)
        t += 1; tris[t, :] = [a, b, d]
        t += 1; tris[t, :] = [a, d, c]
    end
    return nodes, tris
end

@testset "SPDE-latent postfit: getLV / predict / predict_spatial" begin

    # Build a small mesh and fit a Poisson SPDE-latent model.
    Random.seed!(7777)
    m, L = 6, 5.0
    nodes, tris = _grid_mesh_pf(m, L)
    Nn = m * m                              # number of mesh nodes

    # Training locations: a subset of mesh nodes (deterministic, no random jitter).
    site_nodes = collect(1:3:Nn)            # every 3rd node → 12 sites
    locs = nodes[site_nodes, :]
    M = size(locs, 1)
    p = 3; K = 1

    Y = rand(0:4, p, M)

    # Fit with a small iteration budget (just enough for the test to run quickly).
    fit = fit_spde_latent_gllvm(Y, nodes, tris, locs;
                                family = Poisson(), K = K,
                                iterations = 40, newton_maxiter = 40)

    # ---- Shape checks -------------------------------------------------------

    @testset "getLV returns M×K" begin
        Z = GLLVModels.getLV(fit, Y, locs)
        @test size(Z) == (M, K)
        @test all(isfinite, Z)
    end

    @testset "predict returns p×M (link)" begin
        η = GLLVModels.predict(fit, Y, locs; type = :link)
        @test size(η) == (p, M)
        @test all(isfinite, η)
    end

    @testset "predict returns p×M (response)" begin
        μ = GLLVModels.predict(fit, Y, locs; type = :response)
        @test size(μ) == (p, M)
        @test all(isfinite, μ)
        @test all(μ .> 0)                   # Poisson means are positive
    end

    @testset "predict_spatial at M′ new locs returns p×M′" begin
        # New locations: interior points of the mesh (not coinciding with nodes).
        xs_new = range(0.3, L - 0.3; length = 5)
        new_locs = hcat([x for x in xs_new, y in xs_new][:],
                        [y for x in xs_new, y in xs_new][:])
        M_new = size(new_locs, 1)

        η_new = GLLVModels.predict_spatial(fit, Y, locs, new_locs; type = :link)
        @test size(η_new) == (p, M_new)
        @test all(isfinite, η_new)

        μ_new = GLLVModels.predict_spatial(fit, Y, locs, new_locs; type = :response)
        @test size(μ_new) == (p, M_new)
        @test all(isfinite, μ_new)
        @test all(μ_new .> 0)
    end

    # ---- Consistency anchor -------------------------------------------------
    # predict_spatial(fit, Y, locs, locs) must equal predict(fit, Y, locs)
    # to machine precision: same projector rows → identical η.

    @testset "Consistency: predict_spatial(new_locs=locs) == predict(locs)" begin
        η_train   = GLLVModels.predict(fit, Y, locs; type = :link)
        η_spatial = GLLVModels.predict_spatial(fit, Y, locs, locs; type = :link)
        @test η_train ≈ η_spatial          # should be bitwise equal (same computation)
    end

    # ---- Mode stationarity anchor -------------------------------------------
    # At the returned field mode Û, the gradient of the Laplace objective
    #   φ(U) = ℓ_data(U) − ½ Σ_k u_kᵀ Q u_k
    # satisfies ∇φ(Û) = Aᵀ S Λ − Q Û ≈ 0 (stationarity condition).
    # We verify that max|∇φ(Û)| < 1e-6 at the mode returned by getLV.

    @testset "Mode stationarity: |∇φ(Û)| < 1e-6" begin
        # Reconstruct Q and A (same parameters as the fit).
        Cdiag, G = spde_fem(nodes, tris)
        Q  = spde_precision(Cdiag, G, fit.κ, fit.τ; α = 2)
        Qs = sparse(Q)
        A  = spde_projector(nodes, tris, locs)

        # Retrieve Û and Z = A·Û from getLV.
        Z, U = GLLVModels.getLV(fit, Y, locs; return_nodes = true)

        # Compute score S (p×M) at the mode.
        link = fit.link
        Λ    = fit.Λ
        β    = fit.β
        η    = GLLVModels._clamp_eta.(β .+ Λ * Z')
        μ    = GLLVModels._clamp_mu.(Ref(fit.family),
                                 GLLVModels.linkinv.(Ref(link), η))
        me   = GLLVModels.mu_eta.(Ref(link), η)
        Ntr  = ones(p, M)
        S    = GLLVModels._glm_score.(Ref(fit.family), μ, Ntr, me, Y)

        # Gradient: N×K matrix.
        Grad = A' * (S' * Λ) - Qs * U

        @test maximum(abs, Grad) < 1e-6
    end

    # ---- getLV return_nodes flag -------------------------------------------

    @testset "getLV return_nodes=true exposes Û (N×K)" begin
        Z, U = GLLVModels.getLV(fit, Y, locs; return_nodes = true)
        @test size(Z) == (M, K)
        @test size(U) == (Nn, K)
        @test all(isfinite, U)
        # Z must equal A·U exactly.
        A = spde_projector(nodes, tris, locs)
        @test A * U ≈ Z
    end

    @testset "aic / bic wired for SPDELatentFit" begin
        k = p + GLLVModels.rr_theta_len(p, K) + 1     # β + Λ + κ (τ not counted); Poisson ⇒ no dispersion param
        @test GLLVModels._nparams(fit) == k
        @test aic(fit) ≈ 2k - 2 * fit.loglik
        @test bic(fit, M) ≈ k * log(M) - 2 * fit.loglik
    end

    @testset "confint_spde_latent (Wald)" begin
        ci = confint_spde_latent(fit, Y, locs)
        nterm = p + GLLVModels.rr_theta_len(p, K) + 2     # β + Λ + κ + τ (Poisson: no dispersion)
        @test length(ci.term) == nterm
        @test ci.method == :wald
        @test "kappa" in ci.term
        @test "tau" in ci.term
        # κ and τ are reported on the positive scale.
        iκ = findfirst(==("kappa"), ci.term); iτ = findfirst(==("tau"), ci.term)
        @test ci.estimate[iκ] > 0 && ci.estimate[iτ] > 0
        @test isapprox(ci.estimate[iκ], fit.κ; rtol = 1e-6)
        @test isapprox(ci.estimate[iτ], fit.τ; rtol = 1e-6)
        # Finite-SE intervals bracket their estimates.
        for i in eachindex(ci.term)
            if isfinite(ci.lower[i]) && isfinite(ci.upper[i])
                @test ci.lower[i] ≤ ci.estimate[i] ≤ ci.upper[i]
            end
        end
    end

    @testset "coef_table for SPDELatentFit" begin
        ct = coef_table(fit, Y, locs)
        @test ct isa GllvmCoefTable
        @test length(ct.term) == p + GLLVModels.rr_theta_len(p, K) + 2
    end

end

@testset "confint_spde_latent uses the fit's α and checks the objective (#779)" begin
    Random.seed!(7779)
    m, L = 6, 5.0
    nodes, tris = _grid_mesh_pf(m, L)
    site_nodes = collect(1:2:(m * m))       # 18 sites
    locs = nodes[site_nodes, :]
    M = size(locs, 1); p = 3; K = 1
    z = sin.(locs[:, 1]) .+ 0.5 .* cos.(locs[:, 2])
    lam = [0.9, 0.6, -0.7]
    Y = [rand(Poisson(exp(0.7 + lam[t] * z[s]))) for t in 1:p, s in 1:M]

    fit1 = fit_spde_latent_gllvm(Y, nodes, tris, locs; family = Poisson(), K = K,
                                 α = 1, iterations = 40, newton_maxiter = 40)
    fit2 = fit_spde_latent_gllvm(Y, nodes, tris, locs; family = Poisson(), K = K,
                                 α = 2, iterations = 40, newton_maxiter = 40)
    @test fit1.α == 1
    @test fit2.α == 2

    # Default α is the fit's α: same table as the explicit α = 1, and not the α = 2 table.
    # (NaN SEs can occur for a Λ term at a boundary; compare with nans = true.)
    ci_def = confint_spde_latent(fit1, Y, locs)
    ci_a1  = confint_spde_latent(fit1, Y, locs; α = 1)
    keep = [i for (i, t) in enumerate(ci_def.term) if !startswith(t, "Lambda")]
    @test all(isfinite, ci_def.se[keep])
    @test isapprox(ci_def.se, ci_a1.se; nans = true)
    # An explicit mismatching α is still allowed (a different model, no consistency check).
    ci_a2 = confint_spde_latent(fit1, Y, locs; α = 2)
    @test !isapprox(ci_a2.se[keep], ci_def.se[keep])
    # The α = 2 fit is unchanged by the default.
    @test isapprox(confint_spde_latent(fit2, Y, locs).se,
                   confint_spde_latent(fit2, Y, locs; α = 2).se; nans = true)

    # The objective at fit.θ reproduces fit.loglik, so a wrong locs (here the sites
    # in reverse order) is refused.
    wrong_locs = locs[end:-1:1, :]
    @test_throws ArgumentError confint_spde_latent(fit1, Y, wrong_locs)
    @test_throws ArgumentError confint_spde_latent(fit2, Y, wrong_locs)
end

@testset "SPDE-latent nobs counts sites, not mesh nodes" begin
    Random.seed!(7778)
    nodes, tris = _grid_mesh_pf(6, 5.0)                 # 36 mesh nodes
    locs = nodes[collect(1:3:36), :]                    # 12 sites
    p, M = 3, size(locs, 1)
    Y = rand(0:4, p, M)
    fit = fit_spde_latent_gllvm(Y, nodes, tris, locs; family = Poisson(), K = 1,
                                iterations = 20, newton_maxiter = 40)
    @test M != size(nodes, 1)
    @test GLLVModels.StatsAPI.nobs(fit) == p * M
    @test GLLVModels.StatsAPI.nobs(fit) != p * size(nodes, 1)
end

@testset "Gaussian SPDE identity link keeps large predictors" begin
    nodes, triangles = _grid_mesh_pf(2, 1.0)
    Y = [0.2 0.4 1.3 -0.1; 1.1 0.4 2.1 0.8]
    β = [0.5, 1.0]
    Λ = reshape([0.7, -0.4], 2, 1)
    κ, τ, variance = 1.2, 1.1, 0.35
    link = GLLVModels.IdentityLink()
    family = GLLVModels.Normal(0, sqrt(variance))
    trials = ones(size(Y))
    Cdiag, G = spde_fem(nodes, triangles)
    Q = spde_precision(Cdiag, G, κ, τ)
    A = spde_projector(nodes, triangles, nodes)
    shift = [80.0, -60.0]
    objective(y, intercept) = spde_latent_marginal_loglik(
        family, y, trials, Λ, intercept, link, A, Q)
    @test isfinite(objective(Y, β))
    @test objective(Y .+ shift, β .+ shift) ≈ objective(Y, β) atol=1e-10 rtol=0
end

@testset "Ordinary Gaussian spatial simulation follows the fitted row order" begin
    nodes, triangles = _grid_mesh_pf(3, 1.0)
    unit = ["u$i" for i in axes(nodes, 1)]
    mesh = make_mesh((; unit, x=nodes[:, 1], y=nodes[:, 2]), [:x, :y];
                     mesh=(nodes, triangles), id_col=:unit)
    values = [sin(i) + j * cos(2i) for j in 1:2, i in eachindex(unit)]
    long = (unit=reverse(repeat(unit; inner=2)),
            response=reverse(repeat(["a", "b"]; outer=length(unit))),
            value=reverse(vec(values)))
    fit = gllvm(:(value ~ 0 + response +
                  spatial(0 + response | coords, mesh=mesh, mode=:latent, unique=true)),
                long; unit=:unit, kernel_env=(; mesh), iterations=30)

    prediction = predict(fit)
    @test prediction.unit == long.unit
    @test prediction.response == long.response
    seed = 628
    draws = simulate(fit; seed, nsim=2)
    conditional = simulate(fit; seed, nsim=2, condition_on_RE=true)
    @test size(draws) == size(conditional) == (length(long.value), 2)
    @test all(isfinite, draws)
    @test simulate(fit; seed)[:, 1] == draws[:, 1]
    @test maximum(abs, draws .- conditional) > 1e-3

    result = diagnostic_table(residuals(fit; type=:simulation_rank, response="b",
                                        scale=:uniform, nsim=9, seed))
    rows = findall(==("b"), long.response)
    @test result.var".row" == rows
    @test result.observed == long.value[rows]
    @test all(u -> 0 < u < 1, result.residual)

    qq = predictive_check(fit; residual_type=:simulation_rank, response="b", nsim=9, seed)
    @test diagnostic_table(qq).var".row" == rows
    @test occursin("<circle", repr(MIME"image/svg+xml"(), qq))
    grouped = predictive_check(fit; type=:stat_grouped, stat=:median, nsim=9, seed)
    @test sort(diagnostic_table(grouped).group) == ["a", "b"]
    @test occursin("central 95%", repr(MIME"image/svg+xml"(), grouped))
    density = predictive_check(fit; type=:dens_overlay, response="b", nsim=9, seed)
    @test length(diagnostic_table(density).value) == length(rows) * 10
    @test occursin("stroke-dasharray", repr(MIME"image/svg+xml"(), density))
    @test_throws ArgumentError predictive_check(fit; type=:rootogram)

    @test extract_Sigma(fit) === nothing
    total = @test_logs (:info, r"spatial tier") extract_Sigma(fit; level=:spatial)
    @test total.Sigma.rownames == GLLVModels.StatsAPI.coefnames(fit)
    @test size(total.Sigma) == (2, 2)
    omega = extract_Omega(fit; tiers=:spatial)
    @test omega.Omega == total.Sigma
    @test omega.tiers_used == ["spatial"]
    @test omega.residual_split.sigma2_total == zeros(2)

    entries = extract_Sigma_table(fit; level=:spatial, entries=:offdiag)
    @test length(entries) == 2
    @test all(row -> row.level == "spatial", entries)
    @test entries[1].estimate == entries[2].estimate
    pair = only(extract_correlations(fit; pair=("a", "b")))
    @test pair.method == "none"
    @test pair.correlation ≈ total.R["a", "b"]
    boot = @test_logs (:info, r"Fisher-z Wald") extract_correlations(fit; method=:bootstrap)
    @test only(boot).method == "wald"
    @test only(boot).interval_status == "target_specific_uncalibrated"
    @test_throws ArgumentError extract_Omega(fit)
    @test_throws ArgumentError sigma(fit)
end
