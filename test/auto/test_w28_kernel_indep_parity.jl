module W28KernelIndepParityTests

using GLLVModels
using LinearAlgebra
using Random
using Test

@testset "kernel_indep matrix contract" begin
    Y = randn(Random.Xoshiro(28041), 2, 4)
    K = [1.5 0.3; 0.3 0.8]
    groups = [2, 1, 2, 1]
    fit = fit_kernel_indep_gllvm

    @testset "separate and shared variances at fixed starts" begin
        beta = [0.2, -0.1]
        sigma = 0.4
        for common in (false, true)
            sd = common ? [0.6] : [0.6, 0.3]
            opts = (; common, start = [beta; log.(sd)], sigma_eps_fixed = sigma,
                    coefficient_names = [:a, :b], iterations = 0, g_tol = 1e-7)
            f = if common
                fit(Y, K, Tuple(groups); name = :site, opts...)
            else
                fit(Matrix{Any}(Y), Matrix{Union{Missing,Float64}}(K);
                    groups, name = "site", rho = 1.0, opts...)
            end
            @test f isa GaussianSourcesFit
            s = only(f.sources)
            @test s.name === :site && s.mode === :indep && s.rank == 0
            @test s.common === common
            @test s.projection * K * s.projection' == K[groups, groups]
            @test f.coefficient_names == [:a, :b]
            @test coef(f) == beta
            @test coef(f) !== f.beta
            @test nobs(f) == length(Y)
            @test dof(f) == length(opts.start)
            @test f.residual_fixed && f.sigma_eps == sigma
            @test f.iterations == 0
            @test !f.converged
            @test occursin("residual=fixed", sprint(show, f))
            @test occursin("status=$(f.stopping_reason)", sprint(show, f))

            # Sum two independent trait likelihoods, avoiding the engine's Kronecker form.
            variances = common ? fill(only(sd)^2, 2) : sd .^ 2
            @test only(f.trait_covariances) ≈ Diagonal(variances)
            expected = 0.0
            for j in 1:2
                V = variances[j] * K[groups, groups] + sigma^2 * I
                r = Y[j, :] .- beta[j]
                expected -= (4 * log(2pi) + logdet(V) + dot(r, V \ r)) / 2
            end
            @test loglikelihood(f) ≈ expected atol = 1e-10
        end
    end

    @testset "unusual but valid spellings still fit" begin
        ref = fit(Y, K, groups; iterations = 0)
        for f in (fit(Y, K, groups; iterations = 0, rho = true),
                  fit(Y, K, groups; iterations = 0, name = ""),
                  fit(Y, K, permutedims(groups); iterations = 0))
            @test loglikelihood(f) == loglikelihood(ref)
        end
    end

    @testset "invalid inputs fail before fitting" begin
        @test_throws ArgumentError fit(Y, K)
        @test_throws ArgumentError fit(Y, K, groups; groups)
        for bad in (nothing, missing, 1, Iterators.repeated(1), [1, 2], [1, 2, 0, 1], [1, 2, 3, 1],
                    [1, missing, 2, 1], trues(4), Float64.(groups))
            @test_throws ArgumentError fit(Y, K, bad)
        end
        for bad in (zeros(0, 4), zeros(2, 1), fill(NaN, 2, 4), fill(Inf, 2, 4),
                    fill(missing, 2, 4), fill("x", 2, 4))
            @test_throws ArgumentError fit(bad, K, groups)
        end
        for bad in (zeros(0, 0), zeros(2, 3), [1.0 0.5; 0.1 1.0], ones(2, 2),
                    [1.0 2.0; 2.0 1.0], [1.0 NaN; NaN 1.0], [1.0 missing; missing 1.0],
                    fill("x", 2, 2))
            @test_throws ArgumentError fit(Y, bad, groups)
        end
        for (key, values) in ((:name, (2,)), (:common, (1, missing)),
                              (:rho, (missing, 0.5, Inf, NaN, "1")),
                              (:iterations, (-1, 1.5, big(typemax(Int)) + 1)),
                              (:g_tol, (0, Inf, NaN, "bad")),
                              (:rank, (1,)), (:d, (2,)), (:unique, (true,)),
                              (:family, (:gaussian,)), (:unknown, (1,)))
            for value in values
                @test_throws ArgumentError fit(Y, K, groups; key => value)
            end
        end
    end
end

end
