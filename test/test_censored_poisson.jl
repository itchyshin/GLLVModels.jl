using GLLVModels, Test, Random, Distributions, ForwardDiff, LinearAlgebra

# Local wiring until the admit conductor adds the include / export / runtests entry.
if !isdefined(GLLVModels, :CensoredPoisson)
    Base.include(GLLVModels, joinpath(@__DIR__, "..", "src", "families", "censored_poisson.jl"))
end

@testset "censored_poisson family (Julia-forward)" begin

    @testset "stable μ≪C evaluation (ENGINE-GATE 1)" begin
        μ, C = 0.3, 30
        logS = GLLVModels._censored_poisson_logS(μ, C)
        @test isfinite(logS)
        @test logS ≈ logcdf(Gamma(C, 1.0), μ) atol = 1e-12
        # Naive survival collapses in this regime — document the hazard.
        naive = try
            log1p(-cdf(Poisson(μ), C - 1))
        catch
            -Inf
        end
        @test !isfinite(naive) || naive < -1e6
        @test logS < -50   # deeply in the tail, but finite
    end

    @testset "hand-coded η derivatives vs Richardson FD (ENGINE-GATE 2)" begin
        # Richardson extrapolation kills the O(h²) truncation term that forced the
        # earlier loose absolute tolerance, so both η-derivatives are checked on a
        # *relative* scale: first derivative ≤ 1e-8, second derivative ≤ 1e-6.
        # Step sizes are chosen per derivative order (roundoff ∝ 1/h² for the
        # second difference, so it needs the larger step).
        richardson1 = (f, x, h) -> begin
            d = hh -> (f(x + hh) - f(x - hh)) / (2hh)
            (4 * d(h / 2) - d(h)) / 3
        end
        richardson2 = (f, x, h) -> begin
            d = hh -> (f(x + hh) - 2 * f(x) + f(x - hh)) / hh^2
            (4 * d(h / 2) - d(h)) / 3
        end
        cells = [(3.7, 5), (0.3, 30), (0.05, 10), (25.0, 30), (120.0, 100)]
        for (μ, C) in cells
            G = GLLVModels._censored_poisson_G(μ, C)
            # score at LogLink: _glm_score returns G
            s = GLLVModels._glm_score(GLLVModels.CensoredPoisson(), μ, C, μ, 0)
            @test s ≈ G atol = 1e-14
            W = GLLVModels._glm_weight(GLLVModels.CensoredPoisson(), μ, C, μ)
            @test W ≈ G * (G + μ - C) atol = 1e-10
            @test W ≥ -1e-12
            ℓ = η -> GLLVModels._censored_poisson_logS(exp(η), C)
            η = log(μ)
            g2 = G * (C - μ - G)
            @test abs(G - richardson1(ℓ, η, 1e-3)) ≤ 1e-8 * abs(G)
            @test abs(g2 - richardson2(ℓ, η, 5e-3)) ≤ 1e-6 * abs(g2)
        end
    end

    @testset "non-log link rejected (Identity lock)" begin
        Y = [1 2; 3 4]
        N = zeros(Int, 2, 2)
        @test_throws ArgumentError GLLVModels.censored_poisson_marginal_loglik_laplace(
            Y, N, zeros(2, 1), zeros(2), IdentityLink())
        @test isfinite(GLLVModels.censored_poisson_marginal_loglik_laplace(
            Y, N, zeros(2, 1), zeros(2), LogLink()))
    end

    @testset "uncensored path matches Poisson (N≡0)" begin
        Random.seed!(60)
        p, K, n = 4, 1, 40
        β = log.([2.0, 3.5, 1.5, 4.0])
        Y = [rand(Poisson(exp(β[t]))) for t in 1:p, s in 1:n]
        N0 = zeros(Int, p, n)
        ll_c = GLLVModels.censored_poisson_marginal_loglik_laplace(Y, N0, zeros(p, K), β)
        ll_p = GLLVModels.poisson_marginal_loglik_laplace(Y, zeros(p, K), β)
        @test ll_c ≈ ll_p atol = 1e-10
    end

    @testset "Λ=0 exact independent censored Poisson" begin
        Random.seed!(61)
        p, K, n = 3, 2, 30
        β = log.([1.5, 2.0, 2.5])
        Y = Matrix{Int}(undef, p, n)
        N = Matrix{Int}(undef, p, n)
        for t in 1:p, s in 1:n
            if isodd(t + s)
                C = 3 + (t % 3)
                Y[t, s] = C
                N[t, s] = C
            else
                Y[t, s] = rand(Poisson(exp(β[t])))
                N[t, s] = 0
            end
        end
        ll = GLLVModels.censored_poisson_marginal_loglik_laplace(Y, N, zeros(p, K), β)
        ll_indep = sum(begin
            μ = exp(β[t])
            if N[t, s] == 0
                logpdf(Poisson(μ), Y[t, s])
            else
                logcdf(Gamma(N[t, s], 1.0), μ)
            end
        end for t in 1:p, s in 1:n)
        @test ll ≈ ll_indep atol = 1e-8
    end

    @testset "interval-ready (lower,upper) encoding (ENGINE-GATE 4)" begin
        Y = [2 5; 3 1]
        L = [2 5; 3 1]
        U = [2 typemax(Int); 3 1]   # (1,2) right-censored at 5
        Y2, N2 = GLLVModels.censored_bounds_to_YN(L, U)
        @test Y2 == [2 5; 3 1]
        @test N2 == [0 5; 0 0]
        @test_throws ArgumentError GLLVModels.censored_bounds_to_YN([1 2], [3 4])  # finite interval
        @test_throws ArgumentError GLLVModels.censored_bounds_to_YN([0 1], [typemax(Int) 1])  # C=0
    end

    @testset "censored=falses fit matches Poisson smoke" begin
        Random.seed!(62)
        p, n, K = 3, 35, 1
        β = randn(p) .* 0.25 .+ 0.9
        Λ = reshape(0.4 .* randn(p), p, K)
        Y = Matrix{Int}(undef, p, n)
        for s in 1:n
            z = randn(K)
            for t in 1:p
                Y[t, s] = rand(Poisson(exp(β[t] + (Λ * z)[t])))
            end
        end
        fit_c = GLLVModels.fit_censored_poisson_gllvm(Y; K = K, censored = falses(p, n),
                                                 iterations = 60)
        fit_p = fit_poisson_gllvm(Y; K = K, iterations = 60, gradient = :finite)
        @test isfinite(fit_c.loglik)
        @test fit_c.loglik ≈ fit_p.loglik rtol = 1e-5 atol = 1e-3
    end

    @testset "independent Laplace oracle on censored-dominated cell (ENGINE-GATE 3)" begin
        # The engine's Laplace value depends on _glm_score (through the mode) and
        # on _glm_weight (through logdet(Λ'WΛ + I)). Comparing two finite-difference
        # steps of the same objective is vacuous — it re-tests the same kernels.
        # This gate rebuilds the Laplace approximation from `_glm_logpdf` ALONE:
        #   · conditional mode by derivative-free golden-section coordinate ascent
        #   · curvature by Richardson-extrapolated finite-difference Hessian
        # so a wrong score or a wrong weight shows up as a log-likelihood mismatch.

        # Derivative-free 1-D minimiser on a bracket (unimodal conditional posterior).
        gss = (f, a, b) -> begin
            φ = (sqrt(5.0) - 1) / 2
            c = b - φ * (b - a); d = a + φ * (b - a)
            fc = f(c); fd = f(d)
            for _ in 1:200
                if fc < fd
                    b, d, fd = d, c, fc
                    c = b - φ * (b - a); fc = f(c)
                else
                    a, c, fc = c, d, fd
                    d = a + φ * (b - a); fd = f(d)
                end
                (b - a) ≤ 1e-15 * (1 + abs(a) + abs(b)) && break
            end
            (a + b) / 2
        end
        fdhess = (f, x, h) -> begin
            m = length(x); H = zeros(m, m); fmid = f(x)
            for a in 1:m
                xp = copy(x); xp[a] += h
                xm = copy(x); xm[a] -= h
                H[a, a] = (f(xp) - 2 * fmid + f(xm)) / h^2
                for b in (a + 1):m
                    xpp = copy(x); xpp[a] += h; xpp[b] += h
                    xpm = copy(x); xpm[a] += h; xpm[b] -= h
                    xmp = copy(x); xmp[a] -= h; xmp[b] += h
                    xmm = copy(x); xmm[a] -= h; xmm[b] -= h
                    v = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4 * h^2)
                    H[a, b] = v; H[b, a] = v
                end
            end
            H
        end
        rhess = (f, x, h) -> (4 .* fdhess(f, x, h / 2) .- fdhess(f, x, h)) ./ 3

        Random.seed!(63)
        p, n, K = 4, 12, 2
        β = randn(p) .* 0.2 .+ 0.6
        Λ = 0.35 .* randn(p, K)
        Y = Matrix{Int}(undef, p, n)
        N = Matrix{Int}(undef, p, n)
        for s in 1:n, t in 1:p
            if (t + s) % 4 == 0
                Y[t, s] = rand(Poisson(exp(β[t]))); N[t, s] = 0
            else
                C = 3 + ((t + s) % 3)
                Y[t, s] = C; N[t, s] = C
            end
        end
        @test count(!iszero, N) / length(N) ≥ 0.75   # censored-dominated cell

        fam = GLLVModels.CensoredPoisson()
        worst = 0.0
        worst_grad = 0.0
        min_weight = Inf
        for s in 1:n
            ys = Vector(view(Y, :, s)); ns = Vector(view(N, :, s))
            # Site log-joint, built from `_glm_logpdf` only (no score, no weight).
            q = z -> begin
                μ = exp.(β .+ Λ * z)
                acc = -0.5 * dot(z, z)
                for t in 1:p
                    acc += GLLVModels._glm_logpdf(fam, μ[t], ns[t], ys[t])
                end
                acc
            end
            ẑ = zeros(K)
            for _sweep in 1:300
                moved = 0.0
                for d in 1:K
                    along = t -> begin zz = copy(ẑ); zz[d] = t; -q(zz) end
                    znew = gss(along, ẑ[d] - 5.0, ẑ[d] + 5.0)
                    moved = max(moved, abs(znew - ẑ[d]))
                    ẑ[d] = znew
                end
                moved < 1e-13 && break
            end
            # The derivative-free mode really is a stationary point of the log-joint.
            for d in 1:K
                zp = copy(ẑ); zp[d] += 1e-5
                zm = copy(ẑ); zm[d] -= 1e-5
                worst_grad = max(worst_grad, abs((q(zp) - q(zm)) / 2e-5))
            end
            # Laplace: q(ẑ) − ½logdet(−∇²q). The (2π)^{K/2} factors cancel against
            # the N(0,I) prior normaliser, matching `laplace_loglik_site`'s form.
            ℓ_oracle = q(ẑ) - 0.5 * logdet(-rhess(q, ẑ, 5e-3))
            ℓ_engine = GLLVModels.laplace_loglik_site(fam, ys, ns, Λ, β, LogLink())
            worst = max(worst, abs(ℓ_oracle - ℓ_engine))
            μ̂ = exp.(β .+ Λ * ẑ)
            for t in 1:p
                min_weight = min(min_weight, GLLVModels._glm_weight(fam, μ̂[t], ns[t], μ̂[t]))
            end
        end
        @test worst_grad ≤ 1e-6
        @test min_weight > 0        # the max(W,0) floor is inactive here
        @test worst ≤ 1e-6
    end

    @testset "smoke fit with mixed censored / uncensored" begin
        Random.seed!(64)
        p, n, K = 3, 40, 1
        β = randn(p) .* 0.3 .+ 1.0
        Λ = reshape(0.45 .* randn(p), p, K)
        Y = Matrix{Int}(undef, p, n)
        cens = falses(p, n)
        for s in 1:n
            z = randn(K)
            for t in 1:p
                μ = exp(β[t] + (Λ * z)[t])
                y = rand(Poisson(μ))
                if y ≥ 5 && rand() < 0.4
                    Y[t, s] = 5
                    cens[t, s] = true
                else
                    Y[t, s] = y
                end
            end
        end
        fit = GLLVModels.fit_censored_poisson_gllvm(Y; K = K, censored = cens, iterations = 80)
        @test isfinite(fit.loglik)
        @test size(fit.Λ) == (p, K)
        @test length(fit.theta_packed) == p + GLLVModels.rr_theta_len(p, K)
    end

    @testset "confint Wald SEs (parity scorecard fam_censored_poisson)" begin
        Random.seed!(164)
        p, n, K = 5, 80, 1
        β = fill(1.0, p)
        Λ = reshape(0.35 .* randn(p), p, K)
        Y = Matrix{Int}(undef, p, n)
        cens = falses(p, n)
        for s in 1:n
            z = randn(K)
            for t in 1:p
                μ = exp(β[t] + (Λ * z)[t])
                y = rand(Poisson(μ))
                if y ≥ 4 && rand() < 0.25
                    Y[t, s] = 4
                    cens[t, s] = true
                else
                    Y[t, s] = y
                end
            end
        end
        fit = GLLVModels.fit_censored_poisson_gllvm(Y; K = K, censored = cens, iterations = 120)
        @test fit.converged
        @test size(fit.Yc) == size(Y)
        @test size(fit.Nc) == size(Y)
        tab = GLLVModels.confint(fit, Y; method = :wald)
        @test tab.method == :wald
        @test all(isfinite.(tab.se))
        @test all(tab.se .> 0)
        @test isfinite(tab.pd_hessian)
        ad = GLLVModels._family_ci(fit, Y)
        @test isapprox(ad.nll(ad.θ), -fit.loglik; atol = 1e-8)
    end

    # Scorecard row fam_censored_poisson (seed 164, Laplace). R values are
    # test/fixtures/fam_censored_poisson_se/se.csv, written by
    # generate_fam_censored_poisson_se.R. Comparator is the scorecard rule.
    @testset "fam_censored_poisson Wald SE parity vs gllvmTMB" begin
        dir = joinpath(@__DIR__, "fixtures", "fam_censored_poisson_se")
        function read_csv_rows(path)
            lines = filter(!isempty, readlines(path))
            hdr = [strip(h, '"') for h in split(lines[1], ',')]
            rows = [[strip(c, '"') for c in split(l, ',')] for l in lines[2:end]]
            return hdr, rows
        end
        hdr, rows = read_csv_rows(joinpath(dir, "cenpois.csv"))
        col = Dict(h => j for (j, h) in enumerate(hdr))
        n = length(rows)
        p = 5
        Y = Matrix{Int}(undef, p, n)
        C = falses(p, n)
        for (s, row) in enumerate(rows)
            for j in 1:p
                Y[j, s] = parse(Int, row[col["y$j"]])
                C[j, s] = parse(Int, row[col["c$j"]]) == 1
            end
        end
        fit = GLLVModels.fit_censored_poisson_gllvm(Y; K = 1, censored = C)
        @test fit.converged
        # R logLik from the generating script (PROVENANCE.txt), same Laplace fit.
        r_loglik = -1542.945175443318
        @test abs(fit.loglik - r_loglik) <= 1e-6 + 1e-4 * max(abs(fit.loglik), abs(r_loglik))
        tab = GLLVModels.confint(fit, Y; method = :wald, level = 0.95)
        @test tab.method == :wald
        @test tab.pd_hessian
        _, se_rows = read_csv_rows(joinpath(dir, "se.csv"))
        within(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
        max_abs = Dict("estimate" => 0.0, "se" => 0.0, "lower" => 0.0, "upper" => 0.0)
        for row in se_rows
            term = row[2]
            j = findfirst(==(term), tab.term)
            @test j !== nothing
            j === nothing && continue
            paired = (
                estimate = (tab.estimate[j], parse(Float64, row[3])),
                se = (tab.se[j], parse(Float64, row[4])),
                lower = (tab.lower[j], parse(Float64, row[5])),
                upper = (tab.upper[j], parse(Float64, row[6])),
            )
            for (name, (a, b)) in pairs(paired)
                max_abs[String(name)] = max(max_abs[String(name)], abs(a - b))
                @test within(a, b)
            end
        end
        @info "fam_censored_poisson Wald max abs diff" max_abs loglik = fit.loglik
    end
end
