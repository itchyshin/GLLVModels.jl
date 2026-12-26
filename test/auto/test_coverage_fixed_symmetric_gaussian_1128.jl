# Coverage holes on small validation / design helpers (cursor-cloud-1128).
# Targets src/fixed_coefficients.jl, src/symmetric_admission.jl, src/gaussian_intercept.jl.
using Test
using GLLVModels
using Distributions: Normal
using LinearAlgebra
using SparseArrays
using Random

const _CLI = GLLVModels

@testset "fixed coefficient mask helpers (src/fixed_coefficients.jl)" begin
    @testset "_fixed_zero_mask" begin
        @test _CLI._fixed_zero_mask(nothing, 0, "β_fixed") == Bool[]
        @test _CLI._fixed_zero_mask(nothing, 3, "β_fixed") == [false, false, false]
        @test _CLI._fixed_zero_mask([true, false, true], 3, "β_fixed") == [true, false, true]
        @test_throws ArgumentError _CLI._fixed_zero_mask([true, false], 3, "β_fixed")
        @test_throws ArgumentError _CLI._fixed_zero_mask(nothing, -1, "β_fixed")
        @test _CLI._fixed_zero_mask([1, 3], 3, "β_fixed") == [true, false, true]
        @test_throws ArgumentError _CLI._fixed_zero_mask([0], 3, "β_fixed")
        @test_throws ArgumentError _CLI._fixed_zero_mask([4], 3, "β_fixed")
        @test _CLI._fixed_zero_mask([1.0, 0.0, 1.0], 3, "γ_fixed") == [true, false, true]
        @test _CLI._fixed_zero_mask([1, 2], 3, "γ_fixed") == [true, true, false]
        @test_throws ArgumentError _CLI._fixed_zero_mask([1.5, 2.0], 3, "γ_fixed")
        d = Dict(2 => 0, "3" => 0.0)
        @test _CLI._fixed_zero_mask(d, 3, "γ_fixed") == [false, true, true]
        @test_throws ArgumentError _CLI._fixed_zero_mask(Dict(2 => 1), 3, "γ_fixed")
        @test_throws ArgumentError _CLI._fixed_zero_mask(Dict(0 => 0), 3, "γ_fixed")
        @test_throws ArgumentError _CLI._fixed_zero_mask("bad", 2, "γ_fixed")
    end

    @testset "slice, expand, status, init" begin
        X = zeros(2, 4, 3)
        X[1, 1, 1] = 1.0
        mask = [false, true, false]
        Xs, free = _CLI._slice_fixed_X(X, mask)
        @test free == [1, 3]
        @test size(Xs) == (2, 4, 2)
        @test_throws ArgumentError _CLI._slice_fixed_X(X, [false, true])

        @test _CLI._expand_fixed_zero([1.0, 2.0], mask) == [1.0, 0.0, 2.0]
        @test_throws ArgumentError _CLI._expand_fixed_zero([1.0], mask)

        @test _CLI._fixed_status(mask) == ["estimated", "fixed", "estimated"]

        pars = (β_fixed = [true, false],)
        @test _CLI._pars_fixed_mask(pars, :β_fixed, 2) == [true, false]
        @test _CLI._pars_fixed_mask((;), :β_fixed, 2) == [false, false]
        @test_throws ArgumentError _CLI._pars_fixed_mask((β_fixed = [true],), :β_fixed, 2)

        @test _CLI._fixed_init_free(nothing, mask, "init") === nothing
        @test _CLI._fixed_init_free([0.0, 1.5, 2.0], mask, "init") == [0.0, 2.0]
        @test_throws ArgumentError _CLI._fixed_init_free([1.0], mask, "init")
    end
end

@testset "symmetric admission (src/symmetric_admission.jl)" begin
    @testset "_symmetric_admit dense" begin
        C = [1.0 0.5; 0.5 1.0]
        @test _CLI._symmetric_admit(C, "K") ≈ C
        A = randn(2, 2)
        K0 = A * A' + I
        K = inv(inv(K0))
        out = _CLI._symmetric_admit(Matrix(K), "K")
        @test out ≈ Symmetric(K) atol = 1e-12
        @test_throws ArgumentError _CLI._symmetric_admit([1.0 NaN; 1.0 1.0], "K")
        @test_throws ArgumentError _CLI._symmetric_admit([1.0 100.0; 0.0 1.0], "K")
    end

    @testset "_symmetric_sparse_admit" begin
        Q = sparse([1, 2], [1, 2], [2.0, 3.0], 2, 2)
        @test _CLI._symmetric_sparse_admit(Q, "Q") === Q
        Qasym = sparse([1], [2], [1.0], 2, 2)
        @test_throws ArgumentError _CLI._symmetric_sparse_admit(Qasym, "Q")
    end
end

@testset "Gaussian intercept design (src/gaussian_intercept.jl)" begin
    @testset "design arrays" begin
        p, n = 3, 4
        Xt = _CLI._trait_intercept_design(p, n)
        @test size(Xt) == (p, n, p)
        @test sum(Xt) == p * n
        @test Xt[2, 3, 2] == 1.0
        @test Xt[2, 3, 1] == 0.0
        Xc = _CLI._common_intercept_design(p, n)
        @test all(Xc .== 1.0)
        @test size(Xc) == (p, n, 1)
    end

    @testset "fit_gllvm(Normal()) records trait intercepts" begin
        rng = MersenneTwister(1128)
        Y = randn(rng, 4, 12)
        fit = fit_gllvm(Y; family = Normal(), K = 1, iterations = 80)
        @test _CLI._has_trait_intercepts(fit)
        @test !_CLI._has_common_intercept(fit)
        @test _CLI._has_intercept_design(fit)
        @test length(_CLI._intercept_mean(fit)) == 4
        n = 5
        X0 = _CLI._intercept_design(fit, n)
        @test size(X0) == (4, n, 4)
        @test _CLI._mean_X(fit, nothing, n) == X0
        Xsup = zeros(4, n, 1)
        @test _CLI._mean_X(fit, Xsup, n) == Xsup
    end
end