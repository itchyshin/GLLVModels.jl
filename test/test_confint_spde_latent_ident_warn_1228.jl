# Issue #1228: Lambda and tau are scale-identified; confint should warn (#1228).
using GLLVModels, Test, Random, StableRNGs, Logging

function _grid_mesh(m, L)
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

@testset "confint_spde_latent warns on Lambda/tau identification (#1228)" begin
    Random.seed!(1228)
    nodes, tris = _grid_mesh(5, 1.0)
    M, p = 20, 3
    locs = nodes[rand(1:size(nodes, 1), M), :]
    Y = 0.2 .+ randn(p, M) .* 0.3
    fit = fit_spde_latent_gllvm(Y, nodes, tris, locs; family = GLLVModels.Normal(), K = 1, iterations = 80)
    ci = @test_logs (:warn, r"scale-identified") match_mode = :any confint_spde_latent(fit, Y, locs)
    @test ci.pd_hessian isa Bool
end

# Only Lambda / tau is identified: their rows keep the estimate and carry no interval, and the
# other rows are those of the information with tau held fixed, whatever tau is held at.
@testset "confint_spde_latent: no interval for Lambda and tau, the rest finite (#1228)" begin
    nodes, tris = _grid_mesh(8, 7.0)
    rng = StableRNG(1228)
    p, M = 4, 90
    for K in (1, 2)
        locs = 0.2 .+ 6.6 .* rand(rng, M, 2)
        z = [sin(0.9 * l[1]) + cos(0.7 * l[2]) for l in eachrow(locs)]
        w = [cos(1.3 * l[1] - 0.8 * l[2]) for l in eachrow(locs)]
        Y = 0.3 .+ [1.0, -0.7, 0.5, 0.8] * z' .+ (K - 1) .* [0.4, 0.8, -0.7, 0.3] * w' .+
            0.4 .* randn(rng, p, M)
        fit = fit_spde_latent_gllvm(Y, nodes, tris, locs; family = GLLVModels.Normal(), K = K)
        ci = confint_spde_latent(fit, Y, locs)
        blank = [startswith(t, "Lambda") || t == "tau" for t in ci.term]
        rr = GLLVModels.rr_theta_len(p, K)
        @test length(ci.term) == p + rr + 3 && count(blank) == rr + 1
        @test all(isnan, ci.se[blank]) && all(isnan, ci.lower[blank]) && all(isnan, ci.upper[blank])
        @test ci.estimate[blank] ≈ vcat(GLLVModels.pack_lambda(fit.Λ), fit.τ)
        @test ci.pd_hessian
        @test all(isfinite, ci.se[.!blank]) && all(ci.lower[.!blank] .< ci.estimate[.!blank] .< ci.upper[.!blank])

        # The same model on another scale of (Lambda, tau) gives the same rows.
        for c in (0.2, 5.0)
            same = GLLVModels.SPDELatentFit(fit.β, c .* fit.Λ, fit.κ, c * fit.τ, fit.dispersion,
                                            fit.link, fit.family, fit.loglik, fit.converged,
                                            fit.iterations, fit.nodes, fit.tris)
            cs = confint_spde_latent(same, Y, locs; α = fit.α)
            @test cs.se[.!blank] ≈ ci.se[.!blank] rtol = 1e-3
        end

        # A selector keeps the order of the full table and says nothing about Lambda or tau.
        k = @test_logs min_level = Logging.Warn confint_spde_latent(fit, Y, locs; parm = "kappa")
        @test k.term == ["kappa"] && k.se[1] == ci.se[findfirst(==("kappa"), ci.term)]
        t = confint_spde_latent(fit, Y, locs; parm = "tau")
        @test t.term == ["tau"] && isnan(t.se[1]) && t.estimate[1] ≈ fit.τ
        ct = coef_table(fit, Y, locs)
        @test ct.term == ci.term
        # kappa, tau and the dispersion are estimated on the log scale: coef_table carries
        # their standard errors to the natural scale and gives no test against zero (#2336).
        @test ci.term[ci.log_scale] == ["kappa", "tau", "dispersion"]
        @test isequal(ct.std_error, ifelse.(ci.log_scale, ci.estimate .* ci.se, ci.se))
        @test all(isnan, ct.z[ci.log_scale]) && all(isnan, ct.pvalue[ci.log_scale])
        pos = ci.log_scale .& .!blank
        @test count(pos) == 2 && all(isfinite, ct.std_error[pos])
        other = .!ci.log_scale .& .!blank
        @test ct.z[other] ≈ ci.estimate[other] ./ ci.se[other]
    end
end