# The per-site mode search of `fit_quadratic_gllvm` (PR 1822) fell back to a Gauss-Newton
# step whenever the full curvature of the site objective was not positive definite. Near a
# saddle of the objective that step is tiny: the search crawled away from the saddle, used
# all 100 steps, and `quadratic_loglik_site` returned -Inf at parameter values where a mode
# exists (117 and 134 steps find it). The same fallback certified a stationary point that
# is not a maximum.
#
# The two sites below are from two NB2 fits with two factors (4 species and 10 sites;
# 6 species and 80 sites), evaluated at the estimates of the code before PR 1822.
# refs #1244.
using Test
using GLLVModels
using Distributions: Beta, NegativeBinomial, Poisson
using LinearAlgebra
using StableRNGs

@testset "quadratic mode search where the curvature is not positive definite" begin
    G = GLLVModels
    link = G.LogLink()

    # Central differences of the site objective: gradient and Hessian.
    function fd(q, z; h = 1e-4)
        K = length(z)
        e(i) = (v = zeros(K); v[i] = h; v)
        g = zeros(K); H = zeros(K, K); q0 = q(z)
        for i in 1:K
            g[i] = (q(z .+ e(i)) - q(z .- e(i))) / 2h
            H[i, i] = (q(z .+ e(i)) - 2q0 + q(z .- e(i))) / h^2
            for j in 1:(i - 1)
                H[i, j] = H[j, i] = (q(z .+ e(i) .+ e(j)) - q(z .+ e(i) .- e(j)) -
                                     q(z .- e(i) .+ e(j)) + q(z .- e(i) .- e(j))) / 4h^2
            end
        end
        return g, Symmetric(H)
    end
    # Highest value of the objective on a grid, and the log of the site marginal by the
    # trapezoid rule on that grid (one or two factors).
    function grid(q, K; L = 8.0, h = 0.05)
        ax = range(-L, L; step = h)
        v = K == 1 ? [q([u]) for u in ax] : [q([u, w]) for u in ax, w in ax]
        m = maximum(v)
        return m, m + log(sum(exp.(v .- m))) + K * log(h) - K * log(2π) / 2
    end
    # A certified point must be a local maximum of the site objective: no slope, and no
    # direction of upward curvature (`curv` allows for the error of the differences).
    function is_local_max(q, z; slope = 1e-5, curv = -1e-3)
        g, H = fd(q, z)
        return maximum(abs, g) < slope && eigmax(H) < curv
    end

    site_a = (r = 74.5241406713677, y = [1.0, 7.0, 1.0, 2.0],
        β = [0.7840071643035521, 1.2049348950379186, 0.11164236474128818, 0.07513084184732838],
        Λ = [-0.846001323307907 0.0; -0.6721983514075204 -0.004229858806442299;
             0.3187688840024077 0.33177234948180323; -1.4828991851261364 0.037890353600683255],
        D = [0.001482386049031976 -0.19452213795863763; -0.21118419012107914 0.05812391462962924;
             -0.09537493272346588 0.4287107123217483; -0.15630588431561232 0.16217594028997318])
    site_b = (r = 5.777825094043727, y = [3.0, 0.0, 3.0, 0.0, 0.0, 0.0],
        β = [0.32278204763344953, 0.6440142098248409, 0.20780352650449857,
             0.10171399350516347, 0.0747876144343815, 0.1919479469938117],
        Λ = [-0.2998302518812089 0.0; 0.5789771953197188 -0.15639642412486277;
             -0.38207321256749815 -0.3002288143985256; 0.5983112992955918 0.09037593878094355;
             0.5895358920773904 0.3441841674732883; 0.6877868892011134 -0.6346385611675067],
        D = [-0.3472418048958657 0.39830379112757436; -0.2897478041151641 -0.09255505386274915;
             -0.006467847003222815 -0.016500658095965973; -0.14355975503234916 -0.14718139968058536;
             -0.12296502054370965 0.1266709260103541; 0.08518511058258246 -0.1806429089609637])

    @testset "two NB2 sites that used all 100 steps" for s in (site_a, site_b)
        fam = G._cov_family(NegativeBinomial(), s.r)
        n = ones(Int, length(s.y))
        q(z) = G._quadratic_mode_logpost(fam, s.y, n, s.Λ, s.D, s.β, link, z)
        z, ok = G._quadratic_mode_conv(fam, s.y, n, s.Λ, s.D, s.β, link)
        @test ok
        # Not a narrow pass: 30 steps are enough (the Gauss-Newton fallback needed 117 and 134).
        z30, ok30 = G._quadratic_mode_conv(fam, s.y, n, s.Λ, s.D, s.β, link; maxiter = 30)
        @test ok30 && z30 == z
        @test is_local_max(q, z)
        # Site B has two maxima 0.0005 apart in height; either one is a mode.
        top, quad = grid(q, 2)
        @test q(z) > top - 1e-3
        v = G.quadratic_loglik_site(fam, s.y, n, s.Λ, s.D, s.β, link)
        @test isfinite(v)
        @test abs(v - quad) < 1.0          # Laplace error only (0.17 and 0.47)
    end

    @testset "a stationary point that is not a maximum is not certified" begin
        # One factor, no linear loading, U-shaped species with counts above their mean:
        # the objective is symmetric, z = 0 is stationary and a local MINIMUM. The fallback
        # certified it and returned -23.15 for a site whose log marginal is -11.62.
        p = 4; y = fill(5.0, p); n = ones(Int, p); β = zeros(p)
        Λ = zeros(p, 1); D = fill(0.2, p, 1)
        q(z) = G._quadratic_mode_logpost(Poisson(), y, n, Λ, D, β, link, z)
        z, ok = G._quadratic_mode_conv(Poisson(), y, n, Λ, D, β, link)
        @test ok && abs(z[1]) > 1
        @test is_local_max(q, z)
        top, quad = grid(q, 1)
        @test q(z) > top - 1e-3
        @test abs(G.quadratic_loglik_site(Poisson(), y, n, Λ, D, β, link) - quad) < 1.0

        # Two factors: the second has no linear loading, so the search starts on a ridge
        # where the gradient along that factor is exactly zero and ends at its saddle.
        Λ2 = hcat([0.3, -0.2, 0.4, 0.1], zeros(p)); D2 = hcat(zeros(p), fill(0.2, p))
        q2(z) = G._quadratic_mode_logpost(Poisson(), y, n, Λ2, D2, β, link, z)
        z2, ok2 = G._quadratic_mode_conv(Poisson(), y, n, Λ2, D2, β, link)
        @test ok2 && abs(z2[2]) > 1
        @test is_local_max(q2, z2)
        top2, quad2 = grid(q2, 2)
        @test q2(z2) > top2 - 1e-3
        @test abs(G.quadratic_loglik_site(Poisson(), y, n, Λ2, D2, β, link) - quad2) < 1.0

        # A point of inflection: at z = 0 the gradient and the curvature are both exactly
        # zero and the objective is q(0) - sgn·z^3/6 - z^4/6 + ..., so it rises on one side
        # only. The search must try both senses of the line before it calls z = 0 a mode.
        for sgn in (1.0, -1.0)
            y3 = [1.0, 3.0]; n3 = [1, 1]; β3 = zeros(2)
            Λ3 = reshape([sgn, 0.0], 2, 1); D3 = reshape([0.0, 0.5], 2, 1)
            q3(z) = G._quadratic_mode_logpost(Poisson(), y3, n3, Λ3, D3, β3, link, z)
            @test q3([-0.5sgn]) > q3([0.0]) > q3([0.5sgn])
            z3, ok3 = G._quadratic_mode_conv(Poisson(), y3, n3, Λ3, D3, β3, link)
            @test ok3 && sgn * z3[1] < -0.1
            @test is_local_max(q3, z3)
            @test q3(z3) > first(grid(q3, 1)) - 1e-3
        end
    end

    @testset "a flat-topped maximum is still certified" begin
        # Curvature exactly zero at the maximum z = 0 (the objective falls like z^4): there
        # is no way up from it, so it is a mode.
        y = [5.0]; n = [1]; β = [0.0]; Λ = zeros(1, 1); D = fill(0.125, 1, 1)
        z, ok = G._quadratic_mode_conv(Poisson(), y, n, Λ, D, β, link)
        @test ok && z == [0.0]
        q(u) = G._quadratic_mode_logpost(Poisson(), y, n, Λ, D, β, link, u)
        @test all(q([u]) < q([0.0]) for u in (-1.0, -0.1, 0.1, 1.0))
    end

    @testset "a search that fails is still reported as failed" begin
        fam = G._cov_family(NegativeBinomial(), site_a.r); n = ones(Int, 4)
        # Too few steps for this site (it needs 9).
        z, ok = G._quadratic_mode_conv(fam, site_a.y, n, site_a.Λ, site_a.D, site_a.β, link; maxiter = 5)
        @test !ok && all(isfinite, z)
        @test G.quadratic_loglik_site(fam, site_a.y, n, site_a.Λ, site_a.D, site_a.β, link; maxiter = 5) == -Inf
        # A response that is not finite.
        zi, oki = G._quadratic_mode_conv(Poisson(), [Inf, 1.0], [1, 1], reshape([0.3, -0.2], 2, 1),
                                         reshape([-0.1, 0.2], 2, 1), [0.5, 0.5], link)
        @test !oki
    end

    @testset "a site the first search certifies keeps its mode" begin
        # Two maxima: the first search ends at the higher one, the second search run alone
        # ends 38 units lower. The second must run only where the first fails.
        y = [0.0, 18.0, 40.0]; n = ones(Int, 3); β = [0.1, 1.0, 0.1]
        Λ = [0.8 0.9; -0.6 -0.4; 0.0 -0.6]; D = [-0.6 0.0; 0.5 0.2; 0.6 -0.1]
        q(z) = G._quadratic_mode_logpost(Poisson(), y, n, Λ, D, β, link, z)
        z1, ok1 = G._quadratic_mode_search(Poisson(), y, n, Λ, D, β, link, false, 100, 1e-9)
        z2, ok2 = G._quadratic_mode_search(Poisson(), y, n, Λ, D, β, link, true, 100, 1e-9)
        @test ok1 && ok2 && q(z1) > q(z2) + 30
        z, ok = G._quadratic_mode_conv(Poisson(), y, n, Λ, D, β, link)
        @test ok && z == z1
    end

    @testset "Beta species far from their optimum do not cost the site its value" begin
        # Eight species with optimum u, tolerance t and top (logit scale), one site drawn from
        # them. Just past the mode the mean of the last species is below 1e-6. With the mean
        # held at 1e-6 the search ended there and the site had no value.
        u = [-0.2, -0.8, 1.5, 0.2, -1.7, -1.7, 0.0, -2.0]; t = [1.1, 0.9, 0.8, 0.9, 1.1, 0.8, 1.0, 0.6]
        top = [1.5, 0.9, 0.7, 1.3, 1.9, 0.7, 1.5, 0.5]
        y = [0.455, 0.0528, 0.787, 0.233, 0.0264, 0.0001, 0.872, 0.0001]; n = ones(Int, 8)
        D = reshape(-1 ./ (2 .* t .^ 2), 8, 1); Λ = reshape(u ./ t .^ 2, 8, 1); β = top .- u .^ 2 ./ (2 .* t .^ 2)
        fam = G._cov_family(Beta(), 8.0); logit = G.LogitLink()
        q(z) = G._quadratic_mode_logpost(fam, y, n, Λ, D, β, logit, z)
        z, ok = G._quadratic_mode_conv(fam, y, n, Λ, D, β, logit)
        @test ok && is_local_max(q, z)
        top1, quad = grid(q, 1)
        @test q(z) > top1 - 1e-2
        @test abs(quad - 1.9102661) < 1e-3       # adaptive quadrature of the model's own density
        @test abs(G.quadratic_loglik_site(fam, y, n, Λ, D, β, logit) - quad) < 0.5
    end

    @testset "new random sites: certified means a local maximum" begin
        # Two factors, mixed signs of curvature, counts well away from their means, so that
        # many searches cross a region where the curvature is not positive definite.
        rng = StableRNG(18221223)
        ncert = 0; nsite = 300
        for _ in 1:nsite
            p = 6
            β = 0.3 .+ 0.8 .* rand(rng, p); Λ = 0.7 .* randn(rng, p, 2); D = 0.5 .* randn(rng, p, 2)
            y = floor.(exp.(β .+ 1.5 .* randn(rng, p)))
            fam = G._cov_family(NegativeBinomial(), 3.0); n = ones(Int, p)
            z, ok = G._quadratic_mode_conv(fam, y, n, Λ, D, β, link)
            ok || continue
            ncert += 1
            @test is_local_max(u -> G._quadratic_mode_logpost(fam, y, n, Λ, D, β, link, u), z;
                               slope = 1e-4, curv = 1e-4)
        end
        @test ncert == nsite
    end
end
