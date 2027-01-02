# Issue #1150: `fit_gllvm_cov` and `fit_gllvm_speciescov` must check covariate design rank
# after removing the per-trait intercept subspace, throwing an ArgumentError on constant or
# collinear covariates rather than returning a fit with an arbitrary slope.
using Test, GLLVModels, Random, Distributions, LinearAlgebra, StatsModels

function _cov1150_site_design(p::Integer, cols::AbstractVector...)
    q = length(cols)
    n = length(cols[1])
    X = zeros(Float64, p, n, q)
    @inbounds for (k, col) in enumerate(cols), t in 1:p, s in 1:n
        X[t, s, k] = col[s]
    end
    return X
end

function _cov1150_thrown(f)
    try
        f()
        return nothing
    catch e
        return e
    end
end

function _cov1150_refused_rank(f, caller::AbstractString)
    e = _cov1150_thrown(f)
    return e isa ArgumentError &&
           occursin(caller, e.msg) &&
           occursin("rank-deficient", e.msg) &&
           (occursin("collinear", e.msg) || occursin("constant", e.msg) || occursin("intercept", e.msg))
end

@testset "Issue #1150: covariate design rank validation" begin
    rng = MersenneTwister(1150)
    p, n, K = 4, 40, 1
    x1 = randn(rng, n)
    x2 = randn(rng, n)
    z = randn(rng, n)
    β = [0.4, -0.2, 0.1, 0.3]
    λ = [0.5, -0.4, 0.3, 0.2]
    η = [β[t] + 0.4 * x1[s] - 0.3 * x2[s] + λ[t] * z[s] for t in 1:p, s in 1:n]

    Y_pois = [rand(rng, Poisson(exp(η[t, s]))) for t in 1:p, s in 1:n]
    N_bin = fill(5, p, n)
    Y_bin = [rand(rng, Binomial(5, 1 / (1 + exp(-η[t, s])))) for t in 1:p, s in 1:n]
    Y_gam = [rand(rng, Gamma(4.0, exp(η[t, s]) / 4.0)) for t in 1:p, s in 1:n]
    Y_gaus = η .+ 0.4 .* randn(rng, p, n)

    X_const_3 = fill(3.0, p, n, 1)
    X_const_0 = zeros(Float64, p, n, 1)
    X_const_round = fill(0.1, p, n, 1)                 # running mean has ~1e-16 rounding error
    X_const_int = ones(Int, p, n, 1)
    X_trait_const = zeros(Float64, p, n, 1)
    for t in 1:p
        X_trait_const[t, :, 1] .= (0.1, 0.37, 2.3, 1.7)[t]
    end
    X_collinear = _cov1150_site_design(p, x1, 2.0 .* x1)
    X_affine_collinear = _cov1150_site_design(p, x1, 2.0 .* x1 .+ 3.5)
    X_lin_dep3 = _cov1150_site_design(p, x1, x2, x1 .- 0.5 .* x2)

    X_site_1 = _cov1150_site_design(p, x1)
    X_site_2 = _cov1150_site_design(p, x1, x2)
    X_trait_varying = randn(rng, p, n, 2)
    X_block_species = zeros(Float64, p, n, p)
    for t in 1:p
        X_block_species[t, :, t] .= x1
    end
    X_empty = zeros(Float64, p, n, 0)

    @testset "fit_gllvm_cov rejects rank-deficient designs across families" begin
        families = (
            ("Poisson", Poisson(), Y_pois, (;)),
            ("Binomial", Binomial(), Y_bin, (; N = N_bin)),
            ("Gamma", Gamma(), Y_gam, (;)),
        )
        for (fname, fam, Y, extra) in families
            @testset "$fname" begin
                for Xbad in (X_const_3, X_const_0, X_const_round, X_const_int,
                             X_trait_const, X_collinear, X_affine_collinear, X_lin_dep3)
                    @test _cov1150_refused_rank(
                        () -> fit_gllvm_cov(Y; family = fam, X = Xbad, K = K, iterations = 30, extra...),
                        "fit_gllvm_cov")
                end
            end
        end
    end

    @testset "fit_gllvm_speciescov rejects rank-deficient designs across families" begin
        families = (
            ("Poisson", Poisson(), Y_pois, (;)),
            ("Binomial", Binomial(), Y_bin, (; N = N_bin)),
            ("Gamma", Gamma(), Y_gam, (;)),
        )
        for (fname, fam, Y, extra) in families
            @testset "$fname" begin
                for Xbad in (X_const_3, X_const_0, X_const_round, X_const_int,
                             X_trait_const, X_collinear, X_affine_collinear, X_lin_dep3)
                    @test _cov1150_refused_rank(
                        () -> fit_gllvm_speciescov(Y; family = fam, X = Xbad, K = K, iterations = 30, extra...),
                        "fit_gllvm_speciescov")
                end

                # Deficient on a single trait only: traits 1..p-1 are full rank, trait p is collinear.
                X_one_bad_const = copy(X_trait_varying)
                X_one_bad_const[p, :, 2] .= 4.2
                err_c = _cov1150_thrown(() -> fit_gllvm_speciescov(
                    Y; family = fam, X = X_one_bad_const, K = K, iterations = 30, extra...))
                @test err_c isa ArgumentError
                @test occursin("fit_gllvm_speciescov", err_c.msg)
                @test occursin("trait $p", err_c.msg)

                X_one_bad_col = copy(X_trait_varying)
                X_one_bad_col[p, :, 2] .= 2.0 .* X_one_bad_col[p, :, 1] .+ 1.0
                err_l = _cov1150_thrown(() -> fit_gllvm_speciescov(
                    Y; family = fam, X = X_one_bad_col, K = K, iterations = 30, extra...))
                @test err_l isa ArgumentError
                @test occursin("fit_gllvm_speciescov", err_l.msg)
                @test occursin("trait $p", err_l.msg)
            end
        end
    end

    @testset "valid full-rank, q=0, γ_fixed, and masked designs fit cleanly" begin
        @testset "fit_gllvm_cov (Poisson)" begin
            for Xok in (X_site_1, X_site_2, X_trait_varying, X_block_species, X_empty)
                fit = fit_gllvm_cov(Y_pois; family = Poisson(), X = Xok, K = K, iterations = 40)
                @test fit isa GllvmCovFit
                @test isfinite(fit.loglik)
                @test length(fit.γ) == size(Xok, 3)
                @test all(isfinite, fit.γ)
            end

            # Fixing a collinear or constant column to 0 via γ_fixed leaves a full-rank free design.
            fit_fix_col = fit_gllvm_cov(Y_pois; family = Poisson(), X = X_collinear, K = K,
                                        γ_fixed = [false, true], iterations = 40)
            @test isfinite(fit_fix_col.loglik) && fit_fix_col.γ[2] == 0.0
            X_valid_plus_const = _cov1150_site_design(p, x1, fill(5.0, n))
            fit_fix_const = fit_gllvm_cov(Y_pois; family = Poisson(), X = X_valid_plus_const, K = K,
                                          γ_fixed = [false, true], iterations = 40)
            @test isfinite(fit_fix_const.loglik) && fit_fix_const.γ[2] == 0.0
            fit_fix_all = fit_gllvm_cov(Y_pois; family = Poisson(), X = X_const_3, K = K,
                                        γ_fixed = [true], iterations = 40)
            @test isfinite(fit_fix_all.loglik) && fit_fix_all.γ == [0.0]

            # Masked full-rank design (including NaN at an unobserved cell) succeeds.
            mask = trues(p, n)
            mask[1, 1] = false
            mask[3, 10] = false
            X_masked_ok = copy(X_site_2)
            X_masked_ok[1, 1, 1] = NaN
            fit_m = fit_gllvm_cov(Y_pois; family = Poisson(), X = X_masked_ok, K = K,
                                  mask = mask, iterations = 40)
            @test isfinite(fit_m.loglik)

            # Covariate that varies ONLY on masked cells is constant on observed cells -> refused.
            mask_obs = trues(p, n)
            mask_obs[:, n] .= false
            X_obs_const = zeros(Float64, p, n, 1)
            X_obs_const[:, n, 1] .= 10.0
            @test _cov1150_refused_rank(
                () -> fit_gllvm_cov(Y_pois; family = Poisson(), X = X_obs_const, K = K,
                                    mask = mask_obs, iterations = 30),
                "fit_gllvm_cov")

            # Same check when unobserved cells are passed via `missing` in Y.
            Y_miss = Matrix{Union{Missing, Int}}(Y_pois)
            Y_miss[:, n] .= missing
            @test _cov1150_refused_rank(
                () -> fit_gllvm_cov(Y_miss; family = Poisson(), X = X_obs_const, K = K,
                                    iterations = 30),
                "fit_gllvm_cov")
        end

        @testset "fit_gllvm_speciescov (Poisson)" begin
            for Xok in (X_site_1, X_site_2, X_trait_varying, X_empty)
                fit = fit_gllvm_speciescov(Y_pois; family = Poisson(), X = Xok, K = K, iterations = 40)
                @test fit isa GllvmSpeciesCovFit
                @test isfinite(fit.loglik)
                @test size(fit.B) == (p, size(Xok, 3))
                @test all(isfinite, fit.B)
            end

            mask = trues(p, n)
            mask[2, 5] = false
            X_masked_ok = copy(X_trait_varying)
            X_masked_ok[2, 5, 2] = NaN
            fit_m = fit_gllvm_speciescov(Y_pois; family = Poisson(), X = X_masked_ok, K = K,
                                         mask = mask, iterations = 40)
            @test isfinite(fit_m.loglik)

            # Trait 1 varies only at a masked cell -> constant on observed cells for trait 1.
            mask_t1 = trues(p, n)
            mask_t1[1, n] = false
            X_t1_obs_const = copy(X_site_1)
            X_t1_obs_const[1, 1:(n - 1), 1] .= 2.0
            X_t1_obs_const[1, n, 1] = 99.0
            err_t1 = _cov1150_thrown(() -> fit_gllvm_speciescov(
                Y_pois; family = Poisson(), X = X_t1_obs_const, K = K,
                mask = mask_t1, iterations = 30))
            @test err_t1 isa ArgumentError
            @test occursin("fit_gllvm_speciescov", err_t1.msg)
            @test occursin("trait 1", err_t1.msg)
        end

        @testset "formula front-end (Poisson)" begin
            @test _cov1150_refused_rank(
                () -> gllvm(@formula(y ~ 1 + x), Y_pois, (x = fill(3.0, n),);
                            family = Poisson(), K = K, iterations = 30),
                "fit_gllvm_cov")
            @test _cov1150_refused_rank(
                () -> gllvm(@formula(y ~ 1 + x1 + x2), Y_pois, (x1 = x1, x2 = 2.0 .* x1);
                            family = Poisson(), K = K, iterations = 30),
                "fit_gllvm_cov")
            fit_f = gllvm(@formula(y ~ 1 + x1 + x2), Y_pois, (x1 = x1, x2 = x2);
                          family = Poisson(), K = K, iterations = 40)
            @test fit_f isa GllvmCovFit && isfinite(fit_f.loglik)
        end
    end

    @testset "Gaussian family covariate rank checks" begin
        # Per-variance Gaussian formula route rejects constant and collinear covariates with ArgumentError.
        @test_throws ArgumentError gllvm(@formula(y ~ 1 + x), Y_gaus, (x = fill(3.0, n),);
                                         family = Normal(), K = K, pervar = true, iterations = 30)
        @test_throws ArgumentError gllvm(@formula(y ~ 1 + x1 + x2), Y_gaus,
                                         (x1 = x1, x2 = 2.0 .* x1);
                                         family = Normal(), K = K, pervar = true, iterations = 30)
        fit_pv_site = gllvm(@formula(y ~ 1 + x1 + x2), Y_gaus, (x1 = x1, x2 = x2);
                            family = Normal(), K = K, pervar = true, iterations = 40)
        @test isfinite(fit_pv_site.loglik)
        fit_pv_tv = fit_gaussian_pervar_gllvm(Y_gaus; K = K, X = X_trait_varying, iterations = 40)
        @test isfinite(fit_pv_tv.loglik)

        # Shared-variance Gaussian formula route rejects exact collinearity / constant covariate
        # (zeros gives an exact singular normal matrix; non-zero constants either throw
        # SingularException or report converged = false when rounding hides exact singularity).
        @test_throws SingularException gllvm(@formula(y ~ 1 + x), Y_gaus, (x = zeros(n),);
                                             family = Normal(), K = K, iterations = 30)
        e_g3 = _cov1150_thrown(() -> gllvm(@formula(y ~ 1 + x), Y_gaus, (x = fill(3.0, n),);
                                           family = Normal(), K = K, iterations = 30))
        @test e_g3 isa SingularException || e_g3 isa ArgumentError ||
              (e_g3 === nothing && !gllvm(@formula(y ~ 1 + x), Y_gaus, (x = fill(3.0, n),);
                                          family = Normal(), K = K, iterations = 30).converged)
        fit_g_site = gllvm(@formula(y ~ 1 + x1 + x2), Y_gaus, (x1 = x1, x2 = x2);
                           family = Normal(), K = K, iterations = 40)
        @test isfinite(fit_g_site.logLik)
    end

    @testset "_check_covariate_design_rank helper edge cases" begin
        chk = GLLVModels._check_covariate_design_rank

        # q == 0 passes for 3D and 2D designs
        @test chk(zeros(p, n, 0), "h"; mode = :shared) === nothing
        @test chk(zeros(p, n, 0), "h"; mode = :per_trait) === nothing
        @test chk(zeros(n, 0), "h") === nothing

        # 2D site matrix: valid, constant, collinear, shifted collinear, masked
        X2_ok = hcat(x1, x2)
        @test chk(X2_ok, "h") === nothing
        @test chk(hcat(x1, 1e6 .* (x2 .+ 50.0)), "h") === nothing
        @test_throws ArgumentError chk(fill(3.0, n, 1), "h")
        @test_throws ArgumentError chk(fill(0.1, n, 1), "h")
        @test_throws ArgumentError chk(hcat(x1, 2.0 .* x1), "h")
        @test_throws ArgumentError chk(hcat(x1, 2.0 .* x1 .+ 1e6), "h")
        @test_throws ArgumentError chk(hcat(x1, [NaN; x2[2:end]]), "h")
        @test_throws DimensionMismatch chk(X2_ok, "h"; obs = trues(p, n + 1))

        # 3D array: non-finite standalone check, wrong mask size, too few observed cells
        X3_nan = copy(X_site_1)
        X3_nan[1, 2, 1] = Inf
        @test_throws ArgumentError chk(X3_nan, "h"; mode = :shared)
        @test_throws ArgumentError chk(X3_nan, "h"; mode = :per_trait)
        @test_throws DimensionMismatch chk(X_site_1, "h"; obs = trues(p + 1, n), mode = :shared)

        mask_tiny = falses(p, n)
        mask_tiny[:, 1] .= true                        # only 1 observed site per trait -> 0 residual dof
        @test_throws ArgumentError chk(X_site_1, "h"; obs = mask_tiny, mode = :shared)
        @test_throws ArgumentError chk(X_site_1, "h"; obs = mask_tiny, mode = :per_trait)

        mask_small = falses(p, n)
        mask_small[:, 1:2] .= true                     # 2 observed sites per trait: < q+1 = 3 for q=2
        @test_throws ArgumentError chk(X_site_2, "h"; obs = mask_small, mode = :per_trait)
        @test chk(X_site_1, "h"; obs = mask_small, mode = :per_trait) === nothing
    end
end
