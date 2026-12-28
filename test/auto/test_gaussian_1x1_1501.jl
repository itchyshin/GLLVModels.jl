# refs #1501: fit_gllvm(Y; family = Normal(), K = 1) on Y = reshape([1.0], 1, 1)
# crashed inside Optim/LineSearches with `AssertionError: isfinite(phi_c) && isfinite(dphi_c)`
# because per-trait intercepts interpolate Y with zero residual variance (log(0)).
using Test, GLLVModels, Distributions

@testset "issue 1501: Gaussian 1x1 and constant-species fits" begin
    err_of(f) = try
        f()
        nothing
    catch e
        e
    end

    @testset "Y = reshape([1.0], 1, 1) with K = 1" begin
        Y = reshape([1.0], 1, 1)

        # Zero-mean route stays valid and matches closed-form -0.5 * (log(2π) + 1)
        f_zero = fit_gaussian_gllvm(Y; K = 1)
        @test f_zero.converged
        @test isfinite(f_zero.logLik)
        @test isapprox(f_zero.logLik, -0.5 * (log(2π) + 1); atol = 1e-10)

        f_empty = fit_gaussian_gllvm(Y; K = 1, X = zeros(1, 1, 0))
        @test f_empty.converged
        @test isapprox(f_empty.logLik, f_zero.logLik; atol = 1e-10)

        # Default intercept route throws a clear ArgumentError (never AssertionError)
        e = err_of(() -> fit_gllvm(Y; family = Normal(), K = 1))
        @test e isa ArgumentError
        @test !(e isa AssertionError)
        @test occursin("2 sites", e.msg)

        # Common-intercept phylo route on 1x1 also throws ArgumentError
        e_phy = err_of(() -> fit_gllvm(Y; family = Normal(), K = 1,
            Σ_phy = reshape([1.0], 1, 1), has_phy_unique = true))
        @test e_phy isa ArgumentError

        # All-true mask behaves like complete data
        e_mask = err_of(() -> fit_gllvm(Y; family = Normal(), K = 1, mask = trues(1, 1)))
        @test e_mask isa ArgumentError

        # Explicit intercept (non-PPCA K == p path) throws ArgumentError
        e_x = err_of(() -> fit_gaussian_gllvm(Y; K = 1, X = ones(1, 1, 1)))
        @test e_x isa ArgumentError

        # Explicit intercept with explicit init still caught (p * n <= q)
        e_xi = err_of(() -> fit_gaussian_gllvm(Y; K = 1, X = ones(1, 1, 1),
            λ_init = fill(0.5, 1, 1)))
        @test e_xi isa ArgumentError

        # Identically zero 1x1 matrix throws ArgumentError on both routes
        Y0 = reshape([0.0], 1, 1)
        @test err_of(() -> fit_gllvm(Y0; family = Normal(), K = 1)) isa ArgumentError
        @test err_of(() -> fit_gaussian_gllvm(Y0; K = 1)) isa ArgumentError

        # Integer 1x1 input also throws ArgumentError cleanly
        @test err_of(() -> fit_gllvm(fill(1, 1, 1); family = Normal(), K = 1)) isa ArgumentError
    end

    @testset "Y = reshape([1.0], 1, 1) with K = 0" begin
        Y = reshape([1.0], 1, 1)
        for f in (() -> fit_gllvm(Y; family = Normal(), K = 0),
                  () -> fit_gaussian_gllvm(Y; K = 0))
            e = err_of(f)
            @test e isa ArgumentError
            @test occursin("K must lie in 1:p", e.msg)
        end
    end

    @testset "constant-species matrices" begin
        # Single constant species row: intercept route unbounded, zero-mean finite
        Y1 = fill(2.0, 1, 5)
        e1 = err_of(() -> fit_gllvm(Y1; family = Normal(), K = 1))
        @test e1 isa ArgumentError
        @test occursin("constant", e1.msg)
        f1 = fit_gaussian_gllvm(Y1; K = 1)
        @test f1.converged
        @test isapprox(f1.logLik, -0.5 * 5 * (log(2π) + 1 + log(4.0)); atol = 1e-8)

        # All rows constant (both K < p and K == p, plus non-binary float and integer)
        for Yc in (fill(3.0, 2, 5), fill(0.3, 2, 3), fill(2, 2, 5))
            for K in (1, 2)
                e = err_of(() -> fit_gllvm(Yc; family = Normal(), K = K))
                @test e isa ArgumentError
                @test !(e isa AssertionError)
            end
        end

        # Common-intercept phylo route with all entries identical
        e_phy_c = err_of(() -> fit_gllvm(fill(2.0, 2, 4); family = Normal(), K = 1,
            Σ_phy = [1.0 0.3; 0.3 1.0], has_phy_unique = true))
        @test e_phy_c isa ArgumentError

        # All-zero matrix is unbounded even without intercepts
        Y0 = zeros(2, 5)
        @test err_of(() -> fit_gllvm(Y0; family = Normal(), K = 1)) isa ArgumentError
        @test err_of(() -> fit_gaussian_gllvm(Y0; K = 1)) isa ArgumentError
        @test err_of(() -> fit_gaussian_gllvm(Y0; K = 2)) isa ArgumentError

        # Rank-1 nonzero matrix with zero mean and K = 1 is unbounded (rank ≤ K)
        @test err_of(() -> fit_gaussian_gllvm(fill(1.0, 2, 5); K = 1)) isa ArgumentError

        # One constant row + one varying row (p = 2, K = 1): centered rank 1 ≤ K
        Yp = [1.0 1.0 1.0 1.0; 1.0 2.0 3.0 4.0]
        @test err_of(() -> fit_gllvm(Yp; family = Normal(), K = 1)) isa ArgumentError
        @test isfinite(fit_gaussian_gllvm(Yp; K = 1).logLik)

        # One constant row + two independent varying rows (p = 3, K = 1): centered rank 2 > K
        Yok = [1.0 1.0 1.0 1.0; 1.0 2.0 3.0 4.0; 2.0 0.0 1.0 3.0]
        fok = fit_gllvm(Yok; family = Normal(), K = 1)
        @test isfinite(fok.logLik)
        @test fok.converged
        @test isapprox(fok.pars.β, [1.0, 2.5, 1.5]; atol = 1e-5)

        # Collinear non-constant rows (p = 2, K = 1): centered rank 1 ≤ K
        Ycol = [1.0 2.0 3.0 4.0; 2.0 4.0 6.0 8.0]
        @test err_of(() -> fit_gllvm(Ycol; family = Normal(), K = 1)) isa ArgumentError

        # n == p == 2: trait intercepts drop centered rank to 1, zero mean K = 2 stays valid
        Y2 = [1.0 2.0; 3.0 5.0]
        @test err_of(() -> fit_gllvm(Y2; family = Normal(), K = 1)) isa ArgumentError
        @test err_of(() -> fit_gllvm(Y2; family = Normal(), K = 2)) isa ArgumentError
        f2 = fit_gaussian_gllvm(Y2; K = 2)
        @test f2.converged
        @test isfinite(f2.logLik)
    end

    @testset "n = 1, p > 1 matrices (n_sites < p)" begin
        for Y in (ones(2, 1), reshape([1.0, 2.0], 2, 1),
                  reshape([1.0, 2.0, 3.0], 3, 1), fill(1, 2, 1))
            for f in (() -> fit_gllvm(Y; family = Normal(), K = 1),
                      () -> fit_gaussian_gllvm(Y; K = 1))
                e = err_of(f)
                @test e isa ArgumentError
                @test !(e isa AssertionError)
                @test occursin("n_sites", e.msg)
            end
        end

        for Y in (reshape([1.0, 2.0], 2, 1), reshape([1.0, 2.0, 3.0], 3, 1))
            for f in (() -> fit_gllvm(Y; family = Normal(), K = 2),
                      () -> fit_gaussian_gllvm(Y; K = 2))
                e = err_of(f)
                @test e isa ArgumentError
                @test !(e isa AssertionError)
                @test occursin("n_sites", e.msg)
            end
        end

        # Masked and common-intercept phylo routes on 2x1 also fail cleanly with ArgumentError
        Y21 = reshape([1.0, 2.0], 2, 1)
        e_mask = err_of(() -> fit_gllvm(Y21; family = Normal(), K = 1, mask = trues(2, 1)))
        @test e_mask isa ArgumentError
        @test !(e_mask isa AssertionError)
        @test occursin("n_sites", e_mask.msg)

        e_phy = err_of(() -> fit_gllvm(Y21; family = Normal(), K = 1,
            Σ_phy = [1.0 0.3; 0.3 1.0], has_phy_unique = true))
        @test e_phy isa ArgumentError
        @test !(e_phy isa AssertionError)
        @test occursin("n_sites", e_phy.msg)
    end

    @testset "_gaussian_ols_resid solve failure handling" begin
        y = [1.0 2.0]
        X_sing = zeros(1, 2, 2)
        X_sing[1, 1, :] .= 1.0
        X_sing[1, 2, :] .= 2.0
        @test GLLVModels._gaussian_ols_resid(y, X_sing, 2) === nothing

        X_ok = zeros(1, 2, 2)
        X_ok[1, 1, 1] = 1.0
        X_ok[1, 2, 2] = 1.0
        @test GLLVModels._gaussian_ols_resid(y, X_ok, 2) == zeros(1, 2)
    end
end
