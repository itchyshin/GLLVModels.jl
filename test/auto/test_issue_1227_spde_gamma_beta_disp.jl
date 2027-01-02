# refs #1227: fit_spde_latent_gllvm used to keep the Gamma shape or Beta
# precision of the family marker, report dispersion = NaN, and still set
# converged = true. One shared log-dispersion is now estimated, matching
# Normal / NegativeBinomial on this route and the non-spatial Gamma / Beta
# fitters (which ignore the marker payload).
using GLLVModels, Test, Random, Distributions

function i1227_plogis(x)
    return 1 / (1 + exp(-x))
end

function i1227_lattice(n; lo = -0.1, hi = 1.1)
    xs = range(lo, hi; length = n)
    nodes = zeros(n * n, 2)
    idx(i, j) = (j - 1) * n + i
    for j in 1:n, i in 1:n
        nodes[idx(i, j), :] .= (xs[i], xs[j])
    end
    tris = zeros(Int, 0, 3)
    for j in 1:(n - 1), i in 1:(n - 1)
        a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
        tris = vcat(tris, [a b c], [a c d])
    end
    return nodes, tris
end

function i1227_gamma_data(rng, p, M, lam, z; shape = 4.0)
    return [rand(rng, Gamma(shape, exp(0.3 + 0.5 * lam[t] * z[m]) / shape))
            for t in 1:p, m in 1:M]
end

function i1227_beta_data(rng, p, M, lam, z; precision = 8.0)
    return [rand(rng, Beta(i1227_plogis(0.3 + 0.5 * lam[t] * z[m]) * precision,
                          (1 - i1227_plogis(0.3 + 0.5 * lam[t] * z[m])) * precision))
            for t in 1:p, m in 1:M]
end

@testset "SPDE latent Gamma/Beta joint dispersion (refs #1227)" begin
    @testset "dispersion plumbing" begin
        # Shared helpers stay at origin/main: phylo/coevolution GLM keep Gamma/Beta
        # marker payloads fixed. SPDE-latent helpers estimate one shared dispersion.
        @test GLLVModels._spde_disp_len(Gamma()) == 0
        @test GLLVModels._spde_disp_len(Beta()) == 0
        @test GLLVModels._spde_disp_len(Poisson()) == 0
        @test GLLVModels._spde_make_family(Gamma(1.0, 1.0), [log(4.0)]).α ≈ 1.0
        @test GLLVModels._spde_make_family(Beta(1.0, 1.0), [log(8.0)]).α ≈ 1.0
        @test GLLVModels._spde_disp_init(Gamma(1.0, 1.0), ones(2, 3)) == Float64[]
        @test GLLVModels._spde_disp_init(Beta(1.0, 1.0), ones(2, 3)) == Float64[]
        @test isnan(GLLVModels._spde_disp_value(Gamma(), Float64[]))
        @test isnan(GLLVModels._spde_disp_value(Beta(), Float64[]))
        @test GLLVModels._spde_latent_disp_len(Gamma()) == 1
        @test GLLVModels._spde_latent_disp_len(Beta()) == 1
        @test GLLVModels._spde_latent_disp_len(Poisson()) == 0
        @test GLLVModels._spde_latent_make_family(Gamma(1.0, 1.0), [log(4.0)]).α ≈ 4.0
        @test GLLVModels._spde_latent_make_family(Gamma(8.0, 1.0), [log(4.0)]).α ≈ 4.0
        @test GLLVModels._spde_latent_make_family(Beta(1.0, 1.0), [log(8.0)]).α ≈ 8.0
        @test GLLVModels._spde_latent_make_family(Beta(16.0, 1.0), [log(8.0)]).α ≈ 8.0
        Ydummy = ones(2, 3)
        @test GLLVModels._spde_latent_disp_init(Gamma(1.0, 1.0), Ydummy) == [log(2.0)]
        @test GLLVModels._spde_latent_disp_init(Gamma(8.0, 1.0), Ydummy) == [log(2.0)]
        @test GLLVModels._spde_latent_disp_init(Beta(1.0, 1.0), Ydummy) == [log(10.0)]
        @test GLLVModels._spde_latent_disp_init(Beta(16.0, 1.0), Ydummy) == [log(10.0)]
        @test GLLVModels._spde_latent_disp_value(Gamma(), [log(3.5)]) ≈ 3.5
        @test GLLVModels._spde_latent_disp_value(Beta(), [log(7.0)]) ≈ 7.0
        @test isnan(GLLVModels._spde_latent_disp_value(Poisson(), Float64[]))
    end

    rng = Xoshiro(1227)
    p, M = 4, 36
    lam = [1.0, -0.7, 0.5, 0.8]
    locs = rand(rng, M, 2)
    nodes, tris = i1227_lattice(8)
    z = [sin(4 * l[1]) + cos(3 * l[2]) for l in eachrow(locs)]
    Yg = i1227_gamma_data(rng, p, M, lam, z; shape = 4.0)
    Yb = i1227_beta_data(rng, p, M, lam, z; precision = 8.0)

    @testset "Gamma shape is estimated, marker payload ignored" begin
        f1 = fit_spde_latent_gllvm(Yg, nodes, tris, locs; family = Gamma(1.0, 1.0), K = 1)
        f4 = fit_spde_latent_gllvm(Yg, nodes, tris, locs; family = Gamma(4.0, 1.0), K = 1)
        fd = fit_spde_latent_gllvm(Yg, nodes, tris, locs; family = Gamma(), K = 1)
        @test isfinite(f1.dispersion) && f1.dispersion > 0
        @test isfinite(f4.dispersion) && f4.dispersion > 0
        @test isfinite(fd.dispersion) && fd.dispersion > 0
        @test !isnan(f1.dispersion)
        @test f1.dispersion ≈ f4.dispersion atol = 1e-4 rtol = 1e-4
        @test f1.loglik ≈ f4.loglik atol = 1e-4 rtol = 1e-6
        @test f1.loglik ≈ fd.loglik atol = 1e-4 rtol = 1e-6
        # True shape is 4; a fit that kept Gamma(1) would sit near 1 and far below
        # the estimated-shape log-likelihood (issue #1227 seed-1 gap ≈ 120).
        @test f1.dispersion > 1.5
        Z = GLLVModels.getLV(f1, Yg, locs)
        @test size(Z) == (M, 1) && all(isfinite, Z)
    end

    @testset "Beta precision is estimated, marker payload ignored" begin
        f1 = fit_spde_latent_gllvm(Yb, nodes, tris, locs; family = Beta(1.0, 1.0), K = 1)
        f8 = fit_spde_latent_gllvm(Yb, nodes, tris, locs; family = Beta(8.0, 1.0), K = 1)
        @test isfinite(f1.dispersion) && f1.dispersion > 0
        @test isfinite(f8.dispersion) && f8.dispersion > 0
        @test !isnan(f1.dispersion)
        @test f1.dispersion ≈ f8.dispersion atol = 1e-4 rtol = 1e-4
        @test f1.loglik ≈ f8.loglik atol = 1e-4 rtol = 1e-6
        # True precision is 8; a fit that kept Beta(1) would sit near 1.
        @test f1.dispersion > 2.0
        Z = GLLVModels.getLV(f1, Yb, locs)
        @test size(Z) == (M, 1) && all(isfinite, Z)
    end

    @testset "Poisson still reports NaN dispersion" begin
        Yp = Float64.(rand(rng, Poisson(1.5), p, M))
        fp = fit_spde_latent_gllvm(Yp, nodes, tris, locs; family = Poisson(), K = 1,
                                   iterations = 40)
        @test isnan(fp.dispersion)
        @test isfinite(fp.loglik)
    end
end
