using GLLVModels, Test, Random, LinearAlgebra, Statistics
using Distributions: Normal, quantile

# src/postfit_tables.jl — final missing-surface cluster (core070 spec §1),
# smallest-first per docs/dev-log/core070/final-surface-spec.md.

@testset "postfit_tables.jl — final missing-surface cluster" begin

    @testset "1.1 deviance — -2*loglikelihood, exact R contract" begin
        Random.seed!(1)
        p, K, n = 4, 2, 200
        Λ_true = 0.6 .* randn(p, K)
        y = Λ_true * randn(K, n) + 0.4 .* randn(p, n)
        fit = fit_gaussian_gllvm(y; K = K)
        @test deviance(fit) ≈ -2 * loglikelihood(fit)
        @test deviance(fit) ≈ -2 * fit.logLik
    end

    @testset "1.2 profile_cross_rho_ci — grid interpolation, independent oracle" begin
        # Hand-built quadratic delta_deviance grid, a*(rho - r0)^2, with a
        # known best point r0 and analytically-known bracketing grid points.
        a, r0 = 10.0, 0.13
        r = collect(-1.0:0.1:1.0)
        dd = a .* (r .- r0) .^ 2
        level = 0.95
        thresh = quantile(GLLVModels.Chisq(1), level)

        out = profile_cross_rho_ci(r, dd; level = level)
        @test out.threshold ≈ thresh
        @test out.estimate ≈ r[argmin(dd)]
        @test out.level == level

        # Independent oracle: brute-force the same "walk outward, interpolate
        # at the bracketing pair" rule directly on the sorted grid.
        perm = sortperm(r)
        rs, dds = r[perm], dd[perm]
        best_i = argmin(dds)
        lo = nothing
        for j in (best_i - 1):-1:1
            if dds[j] >= thresh
                x1, y1, x2, y2 = rs[j], dds[j], rs[j + 1], dds[j + 1]
                lo = (x1 + (thresh - y1) * (x2 - x1) / (y2 - y1), true)
                break
            end
        end
        lo === nothing && (lo = (rs[1], false))
        hi = nothing
        for j in (best_i + 1):length(rs)
            if dds[j] >= thresh
                x1, y1, x2, y2 = rs[j - 1], dds[j - 1], rs[j], dds[j]
                hi = (x1 + (thresh - y1) * (x2 - x1) / (y2 - y1), true)
                break
            end
        end
        hi === nothing && (hi = (rs[end], false))

        @test out.lower ≈ clamp(lo[1], -1, 1) atol = 1e-10
        @test out.upper ≈ clamp(hi[1], -1, 1) atol = 1e-10
        @test out.lower_bounded == lo[2]
        @test out.upper_bounded == hi[2]
        @test out.lower_bounded == true
        @test out.upper_bounded == true

        # Truncated grid: drop everything below the lower crossing so that
        # side never crosses the threshold within the retained points.
        keep = r .>= -0.3
        out_trunc = profile_cross_rho_ci(r[keep], dd[keep]; level = level)
        @test out_trunc.lower_bounded == false
        @test out_trunc.lower == minimum(r[keep])
        @test out_trunc.upper_bounded == true

        # A side with no pair of grid points bracketing the threshold has no crossing:
        # it is the grid edge, flagged unbounded. Before the fix a best point above the
        # threshold was extrapolated through, which gave lower = 0.116 > estimate and
        # upper = -0.116 here, and upper = -1 (from a 0/0 slope) for the flat tables.
        # Expected values are gllvmTMB's profile_cross_rho_ci() on the same tables.
        hi = profile_cross_rho_ci([-0.5, 0.0, 0.5], [10.0, 5.0, 10.0])
        @test (hi.estimate, hi.lower, hi.upper) == (0.0, -0.5, 0.5)
        @test !hi.lower_bounded && !hi.upper_bounded
        flat2 = profile_cross_rho_ci([0.0, 0.5], [5.0, 5.0])
        @test (flat2.estimate, flat2.lower, flat2.upper) == (0.0, 0.0, 0.5)
        @test !flat2.lower_bounded && !flat2.upper_bounded
        flat3 = profile_cross_rho_ci([-0.5, 0.0, 0.5], [5.0, 5.0, 5.0])
        @test (flat3.estimate, flat3.lower, flat3.upper) == (-0.5, -0.5, 0.5)
        @test !flat3.lower_bounded && !flat3.upper_bounded
        # One side crosses, the other never reaches the threshold.
        one = profile_cross_rho_ci([-0.5, 0.0, 0.5], [6.0, 0.0, 2.0])
        @test one.lower ≈ -0.320121568391177 rtol = 1e-12
        @test one.lower_bounded && !one.upper_bounded
        @test one.upper == 0.5

        # Errors: too few finite points, bad level.
        @test_throws ArgumentError profile_cross_rho_ci([0.0], [0.0])
        @test_throws ArgumentError profile_cross_rho_ci(r, dd; level = 1.5)
        @test_throws ArgumentError profile_cross_rho_ci([NaN, 0.0], [NaN, 1.0])
    end

    @testset "1.3 predict_cross_covariance — positional, hand-loop oracle" begin
        Random.seed!(3)
        n_H, n_P = 2, 2
        p = n_H + n_P
        A_H = [1.0 0.3; 0.3 1.0]
        A_P = [1.0 0.2; 0.2 1.0]
        W = [1.0 0.0; 0.5 1.0]
        K_star = Matrix(make_cross_kernel(A_H, A_P, W; rho = 0.4))

        L_phy_true = cholesky(Symmetric(K_star)).L
        n = 400
        Λ_unit = 0.5 .* randn(p, 1)
        y = Λ_unit * randn(1, n) .+ (L_phy_true * randn(p, n)) .+ 0.3 .* randn(p, n)
        fit = fit_gaussian_gllvm(y; K = 1, K_phy = 1, Σ_phy = K_star)
        # Moved under the converged rule (SHINICHI-1753-1118): Λ_phy collapses to
        # ~0 on this fixture, so the fit is :boundary rather than converged.
        @test !fit.converged
        @test fit.convergence.status == :boundary
        @test "Λ_phy" in fit.convergence.boundary_params

        row_traits = 1:n_H
        col_traits = (n_H + 1):p
        Γ = extract_Gamma(fit; row_traits = row_traits, col_traits = col_traits)

        # Level kernel is a separate small artificial matrix (e.g. site-level
        # replication kernel) — independent axis from the trait axis.
        Klvl = [1.0 0.3 0.1; 0.3 1.0 0.2; 0.1 0.2 1.0]
        row_levels = [1, 2]
        col_levels = [2, 3]

        out = predict_cross_covariance(fit, Klvl; row_levels = row_levels,
                                       col_levels = col_levels,
                                       row_traits = collect(row_traits),
                                       col_traits = collect(col_traits))

        @test length(out.covariance) == length(row_levels) * length(col_levels) *
                                        length(row_traits) * length(col_traits)
        idx = 0
        for rl in row_levels, cl in col_levels, (ti, rt) in enumerate(row_traits), (tj, ct) in enumerate(col_traits)
            idx += 1
            @test out.row_level[idx] == rl
            @test out.col_level[idx] == cl
            @test out.row_trait[idx] == rt
            @test out.col_trait[idx] == ct
            @test out.kernel_value[idx] == Klvl[rl, cl]
            @test out.gamma_shape[idx] == Γ[ti, tj]
            @test out.covariance[idx] ≈ Γ[ti, tj] * Klvl[rl, cl]
        end

        @test_throws ArgumentError predict_cross_covariance(fit, Klvl;
            row_levels = [0], col_levels = col_levels,
            row_traits = collect(row_traits), col_traits = collect(col_traits))
        @test_throws ArgumentError predict_cross_covariance(fit, Klvl;
            row_levels = row_levels, col_levels = [99],
            row_traits = collect(row_traits), col_traits = collect(col_traits))
    end

    @testset "1.4 predict_missing — masked-cell table" begin
        Random.seed!(4)
        p, K, n = 5, 2, 300
        Λ_true = 0.6 .* randn(p, K)
        Y = Λ_true * randn(K, n) + 0.4 .* randn(p, n)

        mask = trues(p, n)
        cells = [(2, 3), (4, 10), (1, 200)]
        for (r, c) in cells
            mask[r, c] = false
        end

        # Table structure is the claim; g_tol matches the masked posdef stationarity scale.
        fit = fit_gaussian_gllvm(Y; K = K, mask = mask, g_tol = 1e-3)
        @test fit.converged

        out = predict_missing(fit, Y; mask = mask, type = :link)
        @test length(out.row) == length(cells)
        got = Set(zip(out.row, out.col))
        @test got == Set(cells)

        full_pred = predict(fit, Y; type = :link, mask = mask)
        for i in eachindex(out.row)
            @test out.est[i] == full_pred[out.row[i], out.col[i]]
        end

        # complete data (mask === nothing) ⇒ zero-row result.
        out_full = predict_missing(fit, Y)
        @test length(out_full.row) == 0
        @test length(out_full.col) == 0
        @test length(out_full.est) == 0

        @test_throws ArgumentError predict_missing(fit, Y; mask = trues(p + 1, n))
    end

    @testset "1.5 simulate_unit_trait — ADEMP recovery + seed reproducibility" begin
        rng = Random.MersenneTwister(55)
        n_traits, K_B, K_W = 3, 1, 1
        ΛB_true = reshape([0.9, 0.7, 0.5], n_traits, K_B)
        ΛW_true = reshape([0.6, 0.4, 0.3], n_traits, K_W)
        ψ_B = fill(0.3, n_traits)
        ψ_W = fill(0.2, n_traits)
        σ2eps = 0.4

        sim = simulate_unit_trait(rng; n_units = 400, n_obs_per_unit = 4,
                                  n_traits = n_traits, K_B = K_B, K_W = K_W,
                                  Lambda_B = ΛB_true, Lambda_W = ΛW_true,
                                  psi_B = ψ_B, psi_W = ψ_W, sigma2_eps = σ2eps)
        @test size(sim.Y) == (n_traits, 400 * 4)
        @test length(sim.individual) == 400 * 4
        @test sim.truth.Sigma_B ≈ ΛB_true * ΛB_true' + Diagonal(ψ_B) atol = 1e-10
        @test sim.truth.Sigma_W ≈ ΛW_true * ΛW_true' + Diagonal(ψ_W .+ σ2eps) atol = 1e-10

        fitted = fit_twolevel_gaussian(sim.Y, sim.individual; K_B = K_B, K_W = K_W)
        @test fitted.converged
        @test cor(vec(fitted.Σ_B), vec(sim.truth.Sigma_B)) > 0.85
        @test cor(vec(fitted.Σ_W), vec(sim.truth.Sigma_W)) > 0.85
        @test maximum(abs.(diag(fitted.Σ_W) .- diag(sim.truth.Sigma_W))) < 0.15

        # Seed reproducibility: same rng state ⇒ identical draws.
        sim_a = simulate_unit_trait(Random.MersenneTwister(9); n_units = 10,
                                    n_obs_per_unit = 2, n_traits = 3)
        sim_b = simulate_unit_trait(Random.MersenneTwister(9); n_units = 10,
                                    n_obs_per_unit = 2, n_traits = 3)
        @test sim_a.Y == sim_b.Y
        @test sim_a.individual == sim_b.individual

        @test_throws ArgumentError simulate_unit_trait(; n_units = 0)
        @test_throws ArgumentError simulate_unit_trait(; alpha = [1.0, 2.0])

        # psi_B / psi_W are variances. A negative entry used to be drawn as variance 0 while
        # `truth.psi_B` and `truth.Sigma_B` reported the negative value.
        @test_throws ArgumentError simulate_unit_trait(Random.MersenneTwister(1); n_traits = 2,
                                                       psi_B = [-0.5, 0.5])
        @test_throws ArgumentError simulate_unit_trait(Random.MersenneTwister(1); n_traits = 2,
                                                       psi_W = [0.5, -0.1])
        # psi_W + sigma2_eps is positive here, but psi_W itself is still not a variance.
        @test_throws ArgumentError simulate_unit_trait(Random.MersenneTwister(1); n_traits = 2,
                                                       psi_W = [-0.3, 0.5], sigma2_eps = 0.5)
        @test_throws ArgumentError simulate_unit_trait(Random.MersenneTwister(1); n_traits = 2,
                                                       psi_B = [Inf, 0.5])
        # The r_compat route has the same rule, for a single number and for a vector.
        for bad in (Inf, NaN, -0.3, [0.5, Inf], [NaN, 0.5])
            @test_throws ArgumentError simulate_unit_trait(Random.MersenneTwister(1); n_traits = 2,
                                                           psi_B = bad, r_compat = true)
            @test_throws ArgumentError simulate_unit_trait(Random.MersenneTwister(1); n_traits = 2,
                                                           psi_W = bad, r_compat = true)
        end
        # A zero variance is valid: the unit-level draw of that trait is then all loadings.
        sim0 = simulate_unit_trait(Random.MersenneTwister(2); n_units = 5, n_obs_per_unit = 2,
                                   n_traits = 2, psi_B = [0.0, 0.5], psi_W = [0.0, 0.0],
                                   sigma2_eps = 0.0)
        @test all(isfinite, sim0.Y)
        @test all(>=(0), diag(sim0.truth.Sigma_B)) && all(>=(0), diag(sim0.truth.Sigma_W))
    end

    @testset "1.6 profile_cross_rho — duck-typed grid driver" begin
        A_H = [1.0 0.3; 0.3 1.0]
        A_P = [1.0 0.2; 0.2 1.0]
        W = [1.0 0.0; 0.5 1.0]

        # stub refit: known logLik = -(rho - 0.2)^2, mirrors R's stats::lm example.
        stub_refit(K, rho) = (logLik = -(rho - 0.2)^2, converged = true)
        rho_grid = collect(-0.8:0.2:0.8)
        out = profile_cross_rho(A_H, A_P, W, stub_refit; rho_grid = rho_grid)

        @test Set(propertynames(out.table)) ⊇ Set((:rho, :logLik, :relative_logLik,
            :delta_deviance, :is_best, :convergence, :pd_hessian, :status, :error))
        best_idx = argmin(abs.(rho_grid .- 0.2))
        @test out.table.is_best[best_idx]
        @test out.best_rho == rho_grid[best_idx]

        # #732: a higher logLik at an unconverged grid point must not win best_rho.
        trick_refit(K, rho) = (
            logLik = rho ≈ 0.8 ? 0.0 : -(rho - 0.2)^2,
            converged = !(rho ≈ 0.8),
            pd_hessian = true,
        )
        out_trick = profile_cross_rho(A_H, A_P, W, trick_refit;
                                      rho_grid = [-0.2, 0.2, 0.8])
        @test out_trick.best_rho ≈ 0.2
        @test !out_trick.table.is_best[3]
        # Q-F5-1: the reference is the best ELIGIBLE refit; ineligible rows are NaN
        # (as gllvmTMB), so the row with delta_deviance == 0 is the is_best row.
        @test out_trick.table.delta_deviance[2] == 0
        @test out_trick.table.relative_logLik[2] == 0
        @test isnan(out_trick.table.delta_deviance[3])
        @test isnan(out_trick.table.relative_logLik[3])
        @test out_trick.table.delta_deviance[1] ≈ 0.32
        @test argmin(replace(out_trick.table.delta_deviance, NaN => Inf)) == findfirst(out_trick.table.is_best)

        # Q-F5-3: only `:converged` is read; an optim-style `convergence` field is ignored.
        optim_refit(K, rho) = (logLik = -(rho - 0.2)^2, convergence = 0)
        out_optim = profile_cross_rho(A_H, A_P, W, (K, rho) -> (logLik = -(rho - 0.2)^2,
                                      converged = true, convergence = 1); rho_grid = [0.0, 0.2])
        @test all(out_optim.table.convergence)
        @test_throws ArgumentError profile_cross_rho(A_H, A_P, W, optim_refit; rho_grid = [0.0, 0.2])

        # #732: finite_ll is grid indices — findall(..., finite_ll) would treat
        # positions in that short list as grid rows (wrong when point 1 is non-finite).
        sparse_finite_refit(K, rho) = begin
            rho ≈ 0.1 && error("non-finite grid head")
            rho ≈ 0.2 && return (logLik = -1.0, converged = true, pd_hessian = true)
            return (logLik = 0.0, converged = false, pd_hessian = true)
        end
        out_sparse = profile_cross_rho(A_H, A_P, W, sparse_finite_refit;
                                       rho_grid = [0.1, 0.2, 0.3])
        @test out_sparse.table.status[1] == :error
        @test out_sparse.best_rho ≈ 0.2
        @test out_sparse.table.is_best[2]
        @test !out_sparse.table.is_best[1]
        @test !out_sparse.table.is_best[3]

        @test out.table.relative_logLik ≈ out.table.logLik .- maximum(out.table.logLik)
        @test out.table.delta_deviance ≈ 2 .* (maximum(out.table.logLik) .- out.table.logLik)
        @test all(out.table.status .== :ok)
        @test out.fits === nothing

        # error capture: a refit that always throws ⇒ every row errors, and
        # since no finite logLik survives the sweep throws (nothing to rank).
        throwing_refit(K, rho) = error("boom")
        @test_throws ArgumentError profile_cross_rho(A_H, A_P, W, throwing_refit;
            rho_grid = [0.1, 0.2])

        # partial failure — some rho values throw, best is picked from survivors.
        mixed_refit(K, rho) = rho < 0 ? error("bad rho") : (logLik = -(rho - 0.5)^2, converged = true)
        out_mixed = profile_cross_rho(A_H, A_P, W, mixed_refit; rho_grid = [-0.5, 0.3, 0.5],
                                      keep_fits = true)
        @test out_mixed.table.status == [:error, :ok, :ok]
        @test out_mixed.best_rho == 0.5
        @test out_mixed.fits !== nothing
        @test out_mixed.fits[1] === nothing

        @test_throws ArgumentError profile_cross_rho(A_H, A_P, W, stub_refit; rho_grid = [1.5])
        @test_throws ArgumentError profile_cross_rho(A_H, A_P, W, stub_refit; rho_grid = Float64[])

        # R-compatible positional and keyword rho calling forms (additive parity)
        out_kw = profile_cross_rho(A_H, A_P, W, stub_refit; rho = rho_grid)
        @test out_kw.best_rho == out.best_rho
        @test out_kw.table.rho == out.table.rho
        @test out_kw.table.logLik == out.table.logLik

        out_pos = profile_cross_rho(A_H, A_P, W, rho_grid, stub_refit)
        @test out_pos.best_rho == out.best_rho
        @test out_pos.table.rho == out.table.rho
        @test out_pos.table.logLik == out.table.logLik

        @test_throws ArgumentError profile_cross_rho(A_H, A_P, W, stub_refit;
            rho_grid = rho_grid, rho = rho_grid)

        # integration case through fit_coevolution_gaussian: K_star is the
        # n×n column (SPECIES) covariance of the T×n matrix-normal Y, T being
        # the stacked-TRAIT axis — independent of A_H/A_P/W's own dimension.
        Random.seed!(6)
        rho_true = 0.35
        n_species = size(A_H, 1) + size(A_P, 1)   # 4
        K_true = Matrix(make_cross_kernel(A_H, A_P, W; rho = rho_true))
        L_true = cholesky(Symmetric(K_true)).L    # n_species × n_species
        T_traits, d = 3, 1
        Λtrait = 0.6 .* randn(T_traits, d)
        Ystack = Λtrait * (randn(d, n_species) * L_true') .+
                 0.4 .* (randn(T_traits, n_species) * L_true')
        function real_refit(K, rho)
            r = fit_coevolution_gaussian(Ystack, K; d = 1)
            return r
        end
        out_real = profile_cross_rho(A_H, A_P, W, real_refit;
                                     rho_grid = [0.0, 0.2, 0.35, 0.5, 0.7])
        @test any(out_real.table.status .== :ok)
        @test isfinite(out_real.best_rho)
    end

    @testset "1.8 varimax stops where stats::varimax stops (Q-E2)" begin
        # R 4.x: set.seed(107); L <- matrix(round(rnorm(24), 2), 8, 3);
        # varimax(L) (default eps = 1e-5). On this matrix eps = 1e-6 moves
        # the loadings by 0.039, so the stopping rule is what is tested.
        L = permutedims(reshape([0.02, 0.53, 1.12, 0.01, 1.95, -0.88, -0.98, -0.58,
            0.31, -0.49, -0.10, 1.37, -0.67, 0.25, 0.36, -0.86, 0.59, 0.03,
            -1.12, 0.76, -1.32, -0.32, 1.15, -1.51], 3, 8))
        V5 = permutedims(reshape([-0.13462050788090157, -0.052161367506689676,
            1.2307950725436472, 0.22379815169728381, 2.1221107157121195,
            0.1534942916094108, -1.0383623073773756, -0.54791607179682245,
            -0.12038146404107336, -0.70170431822631718, -0.66719628716196311,
            1.0906237500530744, -0.70773772785195477, 0.12643690391489701,
            0.3523081292042064, -0.83034794535420586, 0.59861823975497219,
            0.20193685319601151, -0.86922449387528555, 1.3992460136463292,
            -0.92787896438172912, -0.034709101082992605, 1.7439262944376703,
            -0.8139510783031777], 3, 8))
        Lv, Tv = GLLVModels._varimax_rotation(L)
        @test Lv ≈ V5 atol = 1e-10
        @test Tv' * Tv ≈ Matrix(I, 3, 3) atol = 1e-12
        # The tighter stopping rule is still available and does move this matrix.
        Lv6, _ = GLLVModels._varimax_rotation(L; tol = 1e-6)
        @test maximum(abs, Lv6 .- V5) > 1e-3
        # promax(L) (m = 4): column scaling d = diag(solve(U'U)) as in R.
        P5 = permutedims(reshape([0.083891131008847847, 0.45102300366609377,
            1.362431103633031, 0.34228160277262598, 2.3064760985807484,
            0.31338326864715643, -1.1028949955230205, -0.81081080314719189,
            -0.12879646623769717, -0.54477095223447081, -0.35109962203786965,
            1.1870281759265979, -0.65261130735203521, 0.15240199519158629,
            0.42842962338860702, -0.78572504868476511, 0.55442600952743137,
            0.30146165044695072, -0.99779292862142432, 0.89058692888749003,
            -0.88800864146745218, -0.11218486614205933, 1.4504721502595042,
            -0.77241184559911491], 3, 8))
        Lp, Tp = GLLVModels._promax_rotation(L)
        @test Lp ≈ P5 atol = 1e-10
        @test Lp ≈ L * Tp atol = 1e-10
    end

    @testset "1.8 varimax/promax vs stats:: on K = 2 and a Kaiser-sensitive K = 3 (Q-E2)" begin
        # R 4.6.1 (base stats), OPENBLAS_NUM_THREADS=1:
        #   set.seed(11); L2 <- matrix(round(rnorm(12), 2), 6, 2)
        #   set.seed(12); L3 <- matrix(round(rnorm(15), 2), 5, 3)
        #   L3[1, ] <- c(5, 0.1, -0.2)  # one large-norm row: Kaiser scaling matters
        #   varimax(L)$loadings; promax(L)$loadings   (defaults: eps = 1e-5, m = 4)
        L2 = [-0.59 1.32; 0.03 0.62; -1.52 -0.05; -1.36 -1.00; 1.18 -0.83; -0.93 -0.35]
        V2 = [-0.10099919888702986 1.4423242221581726863;
               0.24101802492900190 0.5720229992398233598;
              -1.44479216375372821 0.4748427145443224195;
              -1.62064317117806644 -0.4723512588253592215;
               0.82335728362042226 -1.1846445810913919239;
              -0.99363491869913489 -0.0094682808240974924]
        P2 = [0.27405438473470989 1.4860611201195805808;
              0.38863721969736909 0.5847652770337189443;
             -1.31566044643558255 0.5123613231563021175;
             -1.73684378578169385 -0.4595886430675470424;
              0.51234224189198907 -1.2326946177260833526;
             -0.99211260377325550 0.0065301339556935569]
        Lv2, Tv2 = GLLVModels._varimax_rotation(L2)
        @test Lv2 ≈ V2 atol = 1e-10
        @test Tv2' * Tv2 ≈ Matrix(I, 2, 2) atol = 1e-12
        Lp2, Tp2 = GLLVModels._promax_rotation(L2)
        @test Lp2 ≈ P2 atol = 1e-10
        @test Lp2 ≈ L2 * Tp2 atol = 1e-10

        L3 = [5.0 0.1 -0.2; 1.58 -0.32 -1.29; -0.96 -0.63 -0.78;
              -0.92 -0.11 0.01; -2.0 0.43 -0.15]
        V3 = [2.00310355152948816 2.845358116836279816 -3.597431493274592551;
              0.38480700250432148 0.020441160477065842 -2.028399795351496060;
             -0.25208053596453667 -1.362025246354283903 0.090788940303235727;
             -0.30750968345182017 -0.593938473705343584 0.641307168239938608;
             -1.27233642301859429 -0.975928819467952735 1.279110224332578261]
        P3 = [5.7675691178394191 12.8705577815536110 -12.2562356088981161;
              1.2625264601897834 3.1049613561802185 -4.3396639617880757;
             -1.5014457443187808 -4.5696480775232624 3.3314650771920680;
             -1.0780343600496423 -2.7140980018083787 2.5325878901201260;
             -2.3828515206912182 -3.2537713928317800 2.9781223398588796]
        Lv3, _ = GLLVModels._varimax_rotation(L3)
        @test Lv3 ≈ V3 atol = 1e-10
        Lp3, _ = GLLVModels._promax_rotation(L3)
        @test Lp3 ≈ P3 atol = 1e-8
    end

    @testset "1.8 promax column scaling survives an ill-conditioned U (no U'U Gram inverse)" begin
        # Full-rank loadings (cond ~ 3e4) whose oblique transform U has cond ~ 2e8:
        # forming U'U squares that to ~ 5e16, so diag(inv(U'U)) came out NEGATIVE
        # (sqrt -> DomainError) or inv threw SingularException. The scaling is now
        # taken from the rows of U \ I (diag(inv(U'U)) = squared row norms of inv(U)).
        p = 12
        base = [sin(1.3i) + 0.5 for i in 1:p]
        pert = [cos(2.1i^1.1) for i in 1:p]
        Lill = hcat(base, base .+ 1e-4 .* pert)
        @test rank(Lill) == 2
        Lpi, Tpi = GLLVModels._promax_rotation(Lill)
        @test all(isfinite, Lpi)
        @test Lpi ≈ Lill * Tpi atol = 1e-8
        # R's promax scaling makes diag(solve(U'U)) = 1, i.e. unit row norms of inv(T).
        @test [norm(row) for row in eachrow(inv(Tpi))] ≈ ones(2) atol = 1e-4
    end

    @testset "1.8 varimax/promax edge cases: K = 1 and an all-zero row" begin
        # K = 1: no rotation, identity T (stats::varimax also returns x unchanged).
        L1 = reshape([0.4, -0.7, 1.1, 0.2], 4, 1)
        for rot in (GLLVModels._varimax_rotation, GLLVModels._promax_rotation)
            Lr, Tr = rot(L1)
            @test Lr == L1
            @test Tr == Matrix(I, 1, 1)
        end
        # All-zero row: the Kaiser norm is floored at 1e-12, so the row stays 0
        # and nothing is NaN. (R's stats::varimax would give NaN here, so this
        # pins the Julia guard, not R parity.)
        Lz = [0.02 0.53 1.12; 0.0 0.0 0.0; 0.31 -0.49 -0.10; 1.95 -0.88 -0.98; -0.67 0.25 0.36]
        Lvz, Tvz = GLLVModels._varimax_rotation(Lz)
        @test all(isfinite, Lvz)
        @test all(iszero, Lvz[2, :])
        @test Tvz' * Tvz ≈ Matrix(I, 3, 3) atol = 1e-12
        Lpz, _ = GLLVModels._promax_rotation(Lz)
        @test all(isfinite, Lpz)
        @test all(iszero, Lpz[2, :])
    end

    @testset "1.8 rotate_loadings — varimax/promax invariants" begin
        Random.seed!(8)
        p, K, n = 8, 2, 500
        Λ_true = zeros(p, K)
        Λ_true[1:4, 1] .= 0.8 .* abs.(randn(4))
        Λ_true[5:8, 2] .= 0.8 .* abs.(randn(4))
        y = Λ_true * randn(K, n) + 0.4 .* randn(p, n)
        fit = fit_gaussian_gllvm(y; K = K)

        out_v = rotate_loadings(fit, y; method = :varimax)
        @test out_v.Lambda ≈ fit.pars.Λ * out_v.T atol = 1e-8
        @test out_v.T' * out_v.T ≈ Matrix(I, K, K) atol = 1e-8   # orthogonal
        @test out_v.method === :varimax
        @test issorted(out_v.axis_variance; rev = true)          # order_axes monotone
        for k in 1:K
            @test out_v.Lambda[out_v.anchor_traits[k], k] >= 0    # anchor loads positive
        end

        out_p = rotate_loadings(fit, y; method = :promax)
        @test out_p.Lambda ≈ fit.pars.Λ * out_p.T atol = 1e-8
        @test out_p.scores ≈ getLV(fit, y; rotate = false) * inv(out_p.T)' atol = 1e-6
        @test out_p.method === :promax

        # method = :none / d = 1 identity short-circuit on the ROTATION step
        # (order_axes/sign_anchor postprocessing still applies, as in R).
        out_none = rotate_loadings(fit, y; method = :none, order_axes = false,
                                   sign_anchor = :none)
        @test out_none.Lambda ≈ fit.pars.Λ
        @test out_none.T ≈ Matrix(I, K, K)
        @test out_none.axis_order == 1:K

        fit1 = fit_gaussian_gllvm(y; K = 1)
        out1 = rotate_loadings(fit1, y; method = :varimax, sign_anchor = :none)
        @test out1.Lambda ≈ fit1.pars.Λ
        @test out1.T ≈ Matrix(I, 1, 1)

        # sign_anchor = :none skips the flip.
        out_nosign = rotate_loadings(fit, y; method = :varimax, sign_anchor = :none)
        @test out_nosign.anchor_traits === nothing

        @test_throws ArgumentError rotate_loadings(fit, y; method = :bogus)
        @test_throws ArgumentError rotate_loadings(fit, y; level = :unit_obs)
    end

    @testset "1.9 extract_rotated_loadings_table — tidy wrapper" begin
        Random.seed!(9)
        p, K, n = 6, 2, 500
        Λ_true = zeros(p, K)
        Λ_true[1:3, 1] .= 0.7 .* abs.(randn(3))
        Λ_true[4:6, 2] .= 0.7 .* abs.(randn(3))
        y = Λ_true * randn(K, n) + 0.5 .* randn(p, n)
        fit = fit_gaussian_gllvm(y; K = K)

        rot = rotate_loadings(fit, y; method = :varimax)
        tab = extract_rotated_loadings_table(fit, y; method = :varimax, loading_scale = :raw)

        @test length(tab.trait) == p * K
        idx = 0
        for k in 1:K, t in 1:p
            idx += 1
            @test tab.trait[idx] == t
            @test tab.axis[idx] == k
            @test tab.loading[idx] ≈ rot.Lambda[t, k]
            @test tab.abs_loading[idx] ≈ abs(rot.Lambda[t, k])
            @test tab.axis_variance[idx] ≈ rot.axis_variance[k]
        end
        # axis_share sums to 1 across unique axes.
        share_per_axis = [tab.axis_share[findfirst(==(k), tab.axis)] for k in 1:K]
        @test sum(share_per_axis) ≈ 1.0 atol = 1e-10

        tab_std = extract_rotated_loadings_table(fit, y; method = :varimax, loading_scale = :standardized)
        total_var = diag(extract_Sigma(fit; level = :unit, part = :total).Sigma)
        for k in 1:K, t in 1:p
            i = (k - 1) * p + t
            @test tab_std.loading[i] ≈ rot.Lambda[t, k] / sqrt(total_var[t]) atol = 1e-10
        end
        # axis_variance/axis_share unaffected by standardization (raw-Λ based).
        @test tab_std.axis_variance == tab.axis_variance

        @test_throws ArgumentError extract_rotated_loadings_table(fit, y; loading_scale = :bogus)
    end

    @testset "1.11 extract_coevolution_modules — input checks" begin
        # A trait index outside the matrix was a raw BoundsError, an empty index set an
        # "empty collection" error from the eigenvalue reduction, and a matrix that is not
        # symmetric was accepted (its blocks are symmetrised, Γ is not).
        # Fixed loadings, not random draws: those differ between Julia versions, and the rounding
        # check below moves R by up to 2e-6 times the largest entry of Σ_shared.
        L = [sin(3.0t + 5.0k) for t in 1:6, k in 1:2]
        Σ_shared = L * L' + 0.5I
        out = extract_coevolution_modules(Σ_shared; row_traits = [1, 2, 3], col_traits = [4, 5, 6])
        @test all(s -> s <= 1 + 1e-10, out.modules.singular_value)
        @test_throws ArgumentError extract_coevolution_modules(Σ_shared; row_traits = [0, 1],
                                                               col_traits = [4, 5])
        @test_throws ArgumentError extract_coevolution_modules(Σ_shared; row_traits = [1, 2],
                                                               col_traits = [6, 7])
        @test_throws ArgumentError extract_coevolution_modules(Σ_shared; row_traits = Int[],
                                                               col_traits = [4, 5])
        @test_throws ArgumentError extract_coevolution_modules(Σ_shared; row_traits = [1, 2],
                                                               col_traits = Int[])
        @test_throws ArgumentError extract_coevolution_modules(Σ_shared[1:5, :];
                                                               row_traits = [1, 2], col_traits = [4, 5])
        Σ_asym = copy(Σ_shared); Σ_asym[1, 4] += 1.0
        @test_throws ArgumentError extract_coevolution_modules(Σ_asym; row_traits = [1, 2, 3],
                                                               col_traits = [4, 5, 6])
        Σ_nan = copy(Σ_shared); Σ_nan[2, 5] = NaN; Σ_nan[5, 2] = NaN
        @test_throws ArgumentError extract_coevolution_modules(Σ_nan; row_traits = [1, 2, 3],
                                                               col_traits = [4, 5, 6])
        # A trait outside both index sets is not read: NaN or a one-sided entry there
        # changes nothing.
        ref = extract_coevolution_modules(Σ_shared; row_traits = [1, 2], col_traits = [3, 4])
        Σ_unused = copy(Σ_shared); Σ_unused[6, :] .= NaN; Σ_unused[:, 6] .= NaN; Σ_unused[1, 5] += 1.0
        @test extract_coevolution_modules(Σ_unused; row_traits = [1, 2], col_traits = [3, 4]).R == ref.R
        # An asymmetry of 1e-6 of the largest entry is rounding; 1e-4 is not.
        big = maximum(abs, Σ_shared)
        Σ_near = copy(Σ_shared); Σ_near[1, 4] += 1e-6 * big
        @test extract_coevolution_modules(Σ_near; row_traits = 1:3, col_traits = 4:6).R ≈ out.R atol = 1e-5
        Σ_far = copy(Σ_shared); Σ_far[1, 4] += 1e-4 * big
        @test_throws ArgumentError extract_coevolution_modules(Σ_far; row_traits = 1:3, col_traits = 4:6)
        # Rounding-level asymmetry (a Λ * Λ' product, or a symmetrised sum) is still accepted,
        # and a range or an overlap between the two index sets is allowed as before.
        Σ_round = copy(Σ_shared); Σ_round[1, 4] += 1e-13
        @test extract_coevolution_modules(Σ_round; row_traits = 1:3, col_traits = 4:6).R ≈ out.R atol = 1e-8
        @test size(extract_coevolution_modules(Σ_shared; row_traits = [1, 2], col_traits = [2, 3]).R) == (2, 2)
    end

    @testset "1.11 extract_coevolution_modules — known low-rank Γ, hand SVD" begin
        Random.seed!(11)
        row_traits = 1:3
        col_traits = 4:6
        Σ_row = Diagonal(fill(2.0, 3))    # block-diagonal Σ ⇒ inv-sqrt is diagonal
        Σ_col = Diagonal(fill(3.0, 3))
        U0 = randn(3, 2)
        V0 = randn(3, 2)
        Γ = 0.5 .* (Σ_row^0.5) * U0 * V0' * (Σ_col^0.5)   # known cross block

        Σ_shared = zeros(6, 6)
        Σ_shared[1:3, 1:3] = Σ_row
        Σ_shared[4:6, 4:6] = Σ_col
        Σ_shared[1:3, 4:6] = Γ
        Σ_shared[4:6, 1:3] = Γ'

        out = extract_coevolution_modules(Σ_shared; row_traits = collect(row_traits),
                                          col_traits = collect(col_traits))

        R_expected = (1 / sqrt(2)) .* Γ .* (1 / sqrt(3))
        @test out.R ≈ R_expected atol = 1e-8

        F = svd(R_expected)
        @test out.modules.singular_value ≈ F.S atol = 1e-8
        @test sum(out.modules.squared_share) ≈ 1.0 atol = 1e-10
        @test out.modules.squared_share ≈ (F.S .^ 2) ./ sum(abs2, F.S) atol = 1e-8

        @test length(out.row_axes.trait) == 3 * length(F.S)
        @test length(out.col_axes.trait) == 3 * length(F.S)
        # spot-check one entry against the hand SVD (up to sign ambiguity).
        i1 = findfirst(i -> out.row_axes.trait[i] == 1 && out.row_axes.component[i] == 1, eachindex(out.row_axes.trait))
        @test abs(out.row_axes.loading[i1]) ≈ abs(F.U[1, 1]) atol = 1e-8

        # abort on a numerically-zero Σ block.
        Σ_shared_bad = copy(Σ_shared)
        Σ_shared_bad[1:3, 1:3] .= 0.0
        @test_throws ArgumentError extract_coevolution_modules(Σ_shared_bad;
            row_traits = collect(row_traits), col_traits = collect(col_traits))

        # R = Σ_row^(-1/2) Γ Σ_col^(-1/2) does not change when Σ_shared is multiplied by a
        # constant. Each 3×3 block of a rank-2 ΛΛᵀ has one zero eigenvalue, which is computed
        # as rounding error of about 1e-16 times the largest one. With an absolute cutoff of
        # 1e-8 that error was kept as a direction (wrong singular values) or read as a
        # non-PSD block (ArgumentError) once the largest eigenvalue passed about 1e8.
        # gllvmTMB's cutoff is tol * max(|eigenvalue|, 1).
        for seed in 1:20
            L = randn(Random.MersenneTwister(seed), 6, 2)
            ref = extract_coevolution_modules(L * L'; row_traits = [1, 2, 3], col_traits = [4, 5, 6])
            @test ref.modules.singular_value ≈ [1.0, 1.0, 0.0] atol = 1e-8
            for c in (1e9, 1e12)
                big = extract_coevolution_modules(c .* (L * L'); row_traits = [1, 2, 3],
                                                  col_traits = [4, 5, 6])
                @test big.modules.singular_value ≈ ref.modules.singular_value atol = 1e-6
                @test maximum(abs, big.R) <= 1 + 1e-6
            end
        end
        # A block that is not positive semidefinite, or is zero, is still refused at any scale.
        notpsd = 1e9 .* [1.0 0.0 0.2 0.1; 0.0 -0.5 0.1 0.2; 0.2 0.1 1.0 0.0; 0.1 0.2 0.0 1.0]
        @test_throws ArgumentError extract_coevolution_modules(notpsd; row_traits = [1, 2],
                                                               col_traits = [3, 4])
        tiny = 1e-12 .* [1.0 0.0 0.2 0.1; 0.0 1.0 0.1 0.2; 0.2 0.1 1.0 0.0; 0.1 0.2 0.0 1.0]
        @test_throws ArgumentError extract_coevolution_modules(tiny; row_traits = [1, 2],
                                                               col_traits = [3, 4])
    end

    @testset "1.12 imputed — reduced Gaussian-FIML table" begin
        Random.seed!(12)
        p, K, n = 4, 1, 300
        x_true = randn(n)
        b_x_true = 1.2
        Λ_true = 0.5 .* randn(p, K)
        a_true = 0.3 .* randn(p)
        y = a_true .+ b_x_true .* x_true' .+ Λ_true * randn(K, n) .+ 0.3 .* randn(p, n)

        x = Vector{Union{Missing, Float64}}(x_true)
        miss_idx = sort(randperm(n)[1:20])
        for i in miss_idx
            x[i] = missing
        end

        fitmi = fit_gaussian_mi_fiml(y, x; K = K)
        @test fitmi.converged
        @test fitmi.n_missing == 20

        tab = imputed(fitmi, x)
        @test length(tab.level) == n
        @test all(tab.variable .== :x)
        @test tab.estimate == fitmi.eblup_x   # thin wrapper, direct oracle
        @test all(tab.status .== :se_not_computed)
        @test all(isnan.(tab.std_error))

        # observed flags exactly complement the mask.
        observed_expected = trues(n)
        observed_expected[miss_idx] .= false
        @test tab.observed == observed_expected

        # complete-data oracle: at observed sites, estimate == x itself.
        for i in setdiff(1:n, miss_idx)
            @test tab.estimate[i] == x_true[i]
        end

        # error on a fit with no modelled predictor (a plain GllvmFit).
        Random.seed!(13)
        plain_fit = fit_gaussian_gllvm(randn(4, 100); K = 1)
        @test_throws ArgumentError imputed(plain_fit, x)

        @test_throws ArgumentError imputed(fitmi, x[1:(n - 1)])
    end

    @testset "1.13 tidy — fixed / ran_pars / cutpoint core tiers" begin
        Random.seed!(14)
        p, K, n = 5, 2, 400
        q = 2
        X = randn(p, n, q)
        β_true = 0.4 .* randn(q)   # shared across traits — fit.pars.β has length q
        Λ_true = 0.5 .* randn(p, K)
        Xβ = zeros(p, n)
        for t in 1:p, s in 1:n
            Xβ[t, s] = sum(X[t, s, j] * β_true[j] for j in 1:q)
        end
        y = Xβ .+ Λ_true * randn(K, n) .+ 0.4 .* randn(p, n)
        fit = fit_gaussian_gllvm(y; K = K, X = X, has_diag = true, K_W = 1)
        @test fit.converged

        rows_fixed = tidy(fit, y; effects = :fixed, X = X)
        ct_beta = coef_table(fit, y; parm = "beta", X = X)
        @test length(rows_fixed) == length(ct_beta.term)
        for (r, i) in zip(rows_fixed, eachindex(ct_beta.term))
            @test r.effect === :fixed
            @test r.term == ct_beta.term[i]
            @test r.estimate ≈ ct_beta.estimate[i]
            @test r.std_error === ct_beta.std_error[i] || r.std_error ≈ ct_beta.std_error[i]
            @test r.link === :identity
            @test isnan(r.conf_low)   # conf_int = false default
        end

        rows_fixed_ci = tidy(fit, y; effects = :fixed, conf_int = true, conf_level = 0.9, X = X)
        z = quantile(Normal(), (1 + 0.9) / 2)
        for r in rows_fixed_ci
            if isfinite(r.std_error)
                @test r.conf_low ≈ r.estimate - z * r.std_error atol = 1e-8
                @test r.conf_high ≈ r.estimate + z * r.std_error atol = 1e-8
            end
        end

        rows_cutpoint = tidy(fit, y; effects = :cutpoint, X = X)
        @test rows_cutpoint == NamedTuple[]   # empty-but-typed on a Gaussian fit

        rows_ran = tidy(fit, y; effects = :ran_pars, X = X)
        @test length(rows_ran) == 2p   # sigma_B[1:p] + sigma_W[1:p]
        Σ_unit = extract_Sigma(fit; level = :unit, part = :unique).s
        Σ_unit_obs = extract_Sigma(fit; level = :unit_obs, part = :unique).s
        sigmaB_rows = filter(r -> startswith(r.term, "sigma_B"), rows_ran)
        sigmaW_rows = filter(r -> startswith(r.term, "sigma_W"), rows_ran)
        @test length(sigmaB_rows) == p
        @test length(sigmaW_rows) == p
        for (i, r) in enumerate(sigmaB_rows)
            @test r.estimate ≈ sqrt(Σ_unit[i]) atol = 1e-6
            @test r.link === missing
        end
        for (i, r) in enumerate(sigmaW_rows)
            # unit_obs :unique folds sigma_eps^2 in — check against sigma_W directly.
            @test r.estimate ≈ fit.pars.σ²_W[i]^0.5 atol = 1e-6
        end

        # combined-effects call rbinds tiers.
        rows_all = tidy(fit, y; effects = [:fixed, :ran_pars, :cutpoint], X = X)
        @test length(rows_all) == length(rows_fixed) + length(rows_ran)

        @test_throws ArgumentError tidy(fit, y; effects = [:bogus], X = X)

        # A conf_level outside (0, 1) is an error. It used to come back as an empty
        # table: the tier builders read the ArgumentError as "no such terms".
        @test_throws ArgumentError tidy(fit, y; conf_int = true, conf_level = 1.5, X = X)
        @test_throws ArgumentError tidy(fit, y; conf_level = 0.0, X = X)
        @test_throws ArgumentError tidy(fit, y; effects = :ran_pars, conf_int = true,
                                        conf_level = -0.1, X = X)
        @test_throws ArgumentError tidy(fit, y; effects = :cutpoint, conf_level = 1.0, X = X)

        # no-diag fit: ran_pars tier is empty.
        fit_nodiag = fit_gaussian_gllvm(y; K = K)
        @test tidy(fit_nodiag, y; effects = :ran_pars) == NamedTuple[]
    end

    @testset "1.14 summary — core GllvmSummary" begin
        Random.seed!(15)
        p, K, n = 5, 2, 400
        q = 2
        X = randn(p, n, q)
        β_true = 0.3 .* randn(q)   # shared across traits — fit.pars.β has length q
        Λ_true = 0.5 .* randn(p, K)
        Xβ = zeros(p, n)
        for t in 1:p, s in 1:n
            Xβ[t, s] = sum(X[t, s, j] * β_true[j] for j in 1:q)
        end
        y = Xβ .+ Λ_true * randn(K, n) .+ 0.4 .* randn(p, n)
        fit = fit_gaussian_gllvm(y; K = K, X = X)
        @test fit.converged

        s = summary(fit, y; X = X)
        @test s isa GLLVModels.GllvmSummary
        @test s.p == p
        @test s.K_B == K
        @test s.logLik ≈ fit.logLik
        @test s.converged == fit.converged
        @test s.n_iter == fit.n_iter

        ct = coef_table(fit, y; parm = "beta", X = X)
        @test length(s.fixef) == length(ct.term)
        for (r, i) in zip(s.fixef, eachindex(ct.term))
            @test r.term == ct.term[i]
            @test r.estimate ≈ ct.estimate[i]
        end

        @test s.Sigma_B ≈ extract_Sigma(fit; level = :unit, part = :total).Sigma
        @test s.Sigma_W ≈ extract_Sigma(fit; level = :unit_obs, part = :total).Sigma
        @test s.ICC ≈ extract_ICC_site(fit)
        @test s.communality ≈ extract_communality(fit)
        @test s.se_status === :ok   # clean fit ⇒ :ok

        # se_status three-way classification, unit-tested directly on the
        # underlying rule (a real degenerate-Hessian fixture is not a
        # reliable trigger to construct from a converged fit).
        @test GLLVModels._gllvm_se_status_from_se(Float64[]) === :ok
        @test GLLVModels._gllvm_se_status_from_se([1.0, NaN, 2.0]) === :ok  # one NA does not trip it
        @test GLLVModels._gllvm_se_status_from_se([NaN, NaN]) === :sdreport_nonfinite
        @test GLLVModels._gllvm_se_status_from_se([Inf, NaN]) === :sdreport_nonfinite

        # Base.show does not error.
        io = IOBuffer()
        show(io, s)
        @test occursin("GllvmSummary", String(take!(io)))
    end

end
