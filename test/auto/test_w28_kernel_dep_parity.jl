module W28KernelDepParityTests

using Test, Random, LinearAlgebra, GLLVModels

@testset "kernel_dep matrix contract" begin
    Y = randn(Random.Xoshiro(28017), 2, 4)
    K = [1.0 0.25; 0.25 1.5]
    ids = [2, 1, 2, 1]

    @testset "full trait covariance and repeated units" begin
        opts = (iterations = 0, g_tol = 1e-5, coefficient_names = [:a, :b])
        fit = fit_kernel_dep_gllvm(Matrix{Union{Missing,Float64}}(Y);
            K = Matrix{Union{Missing,Float64}}(K), groups = Tuple(ids),
            name = "cross", known_sigma_eps = 0.4, optimizer = "LBFGS", opts...)
        positional = fit_kernel_dep_gllvm(Y, K, reshape(ids, 2, 2); name = :cross, rho = 1.0,
            sigma_eps_fixed = 0.4, optimizer = :lbfgs, opts...)
        @test fit isa GaussianSourcesFit
        @test fit.parameters == positional.parameters
        @test fit.loglik ≈ positional.loglik
        @test fit.coefficient_names == [:a, :b]
        @test fit.residual_fixed && fit.sigma_eps == 0.4
        @test fit.optimizer_info.requested == :lbfgs
        @test fit.optimizer_info.controls.g_tol == opts.g_tol
        @test fit.iterations == 0
        @test !fit.converged
        source = only(fit.sources)
        @test source.name == :cross && source.mode == :dep
        @test source.projection * K * source.projection' == K[ids, ids]
        B = only(fit.trait_covariances)
        @test isposdef(B)
        @test !iszero(B[1, 2])
        V = kron(K[ids, ids], B) + 0.4^2 * I
        r = vec(Y .- fit.beta)
        expected = -(length(Y) * log(2π) + logdet(V) + dot(r, V \ r)) / 2
        @test loglikelihood(fit) ≈ expected atol = 1e-10 rtol = 0
        @test nobs(fit) == length(Y)
        @test dof(fit) == 2 + 3
        @test coef(fit) == fit.beta
        @test coef(fit) !== fit.beta
        @test occursin("residual=fixed", sprint(show, fit))
        @test occursin("status=$(fit.stopping_reason)", sprint(show, fit))
    end

    @testset "matrix and grouping errors" begin
        @test_throws ArgumentError fit_kernel_dep_gllvm(Y; groups = ids)
        @test_throws ArgumentError fit_kernel_dep_gllvm(Y; K = ids, groups = ids)
        @test_throws ArgumentError fit_kernel_dep_gllvm(Y, K)
        for bad in (zeros(0, 4), Y[:, 1:1], complex.(Y), fill(missing, 2, 4),
                    fill(Inf, 2, 4), fill(NaN, 2, 4))
            @test_throws ArgumentError fit_kernel_dep_gllvm(bad, K, ids)
        end
        for bad in (zeros(0, 0), K[:, 1:1], complex.(K), [1 missing; missing 1],
                    [1 NaN; NaN 1], [1 Inf; Inf 1], [1 0; 1 1], ones(2, 2),
                    [1 2; 2 1])
            @test_throws ArgumentError fit_kernel_dep_gllvm(Y, bad, ids)
        end
        for bad in (nothing, 1, Iterators.countfrom(),
                    ids[1:3], [1, 2, 0, 1], [1, 2, 3, 1], fill(true, 4),
                    float.(ids), [1, 2, missing, 1])
            @test_throws ArgumentError fit_kernel_dep_gllvm(Y, K; groups = bad)
        end
    end

    @testset "calls that ran before stay accepted" begin
        for kw in ((; name = ""), (; rho = true), (; iterations = true), (; g_tol = true))
            @test fit_kernel_dep_gllvm(Y, K, ids; kw...) !== nothing
        end
    end

    @testset "unsupported options fail before optimization" begin
        for name in (missing, 1)
            @test_throws ArgumentError fit_kernel_dep_gllvm(Y, K, ids; name)
        end
        for rho in (missing, "1", 1 + 0im, 0.5, Inf, NaN)
            @test_throws ArgumentError fit_kernel_dep_gllvm(Y, K, ids; rho)
        end
        for key in (:groups, :K, :rank, :d, :num_lv, :common, :unique, :family,
                    :sources, :K_W, :has_diag, :K_phy, :has_phy_unique, :Σ_phy, :typo)
            @test_throws ArgumentError fit_kernel_dep_gllvm(Y, K, ids; key => 1)
        end
        for iterations in (-1, 1.5, missing, big(typemax(Int)) + 1)
            @test_throws ArgumentError fit_kernel_dep_gllvm(Y, K, ids; iterations)
        end
        for value in (true, missing, -1, 0, NaN, Inf, big"1e-500", big"1e500")
            value === true ||
                @test_throws ArgumentError fit_kernel_dep_gllvm(Y, K, ids; g_tol = value)
            @test_throws ArgumentError fit_kernel_dep_gllvm(Y, K, ids; known_sigma_eps = value)
        end
        @test_throws ArgumentError fit_kernel_dep_gllvm(Y, K, ids;
            known_sigma_eps = 0.4, sigma_eps_fixed = 0.4)
        @test_throws ArgumentError fit_kernel_dep_gllvm(Y, K, ids; optimizer = "unknown")
        # Reaching start validation confirms both spellings without a second optimizer compile.
        for optimizer in ("bfgs", :bfgs)
            @test_throws DimensionMismatch fit_kernel_dep_gllvm(Y, K; groups = ids,
                optimizer, start = [0.0])
        end
    end
end

end
