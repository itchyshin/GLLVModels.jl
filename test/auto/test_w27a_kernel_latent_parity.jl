module TestW27AKernelLatentParity

using GLLVModels
using Random
using Test

function check_error(f, fragment)
    err = try
        f()
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin(fragment, sprint(showerror, err))
end

@testset "Wave 27A kernel latent parity" begin
    Y = randn(Random.Xoshiro(2701), 2, 8)
    K = [1.0 0.2; 0.2 1.0]
    g = repeat(1:2; inner = 4)
    opts = (name = "site", sigma_eps_fixed = 0.4, iterations = 15)

    @testset "rank forwarding and Gaussian defaults" begin
        base = fit_kernel_latent_gllvm(Y, K, g, 1; opts...)
        @test isfinite(base.loglik)
        for fit in (
            fit_kernel_latent_gllvm(Y, K; groups = g, opts...),
            fit_kernel_latent_gllvm(Y, K, g; d = 1.0, family = "Gaussian", link = :identity, opts...),
            fit_kernel_latent_gllvm(Y, K; groups = Tuple(g), num_lv = 1, opts...),
            fit_kernel_latent_gllvm(Matrix{Union{Missing,Float64}}(Y), K, g;
                num_lv = 1, family = :gaussian, link = "identity", rho = 1.0, opts...),
        )
            @test fit.loglik ≈ base.loglik atol = 1e-8
            @test fit.trait_covariances[1] ≈ base.trait_covariances[1] atol = 1e-8
            @test only(fit.sources).name == :site
            @test only(fit.sources).rank == 1
        end
        full = fit_kernel_latent_gllvm(Y, K; groups = g, d = 2, opts...)
        @test only(full.sources).mode === :dep
        @test isfinite(full.loglik)
    end

    @testset "required arguments and rank" begin
        check_error(() -> fit_kernel_latent_gllvm(Y, K; d = 1), "groups")
        check_error(() -> fit_kernel_latent_gllvm(Y, K, g), "rank")
        for d in (true, false, 0, -1, 3, 1.5, NaN, Inf, missing, "1", [1])
            check_error(() -> fit_kernel_latent_gllvm(Y, K, g, d), "positive integer")
            check_error(() -> fit_kernel_latent_gllvm(Y, K; groups = g, num_lv = d), "positive integer")
        end
        check_error(() -> fit_kernel_latent_gllvm(Y, K, g; d = 1, num_lv = 2), "only once")
        check_error(() -> fit_kernel_latent_gllvm(Y, K, g, 1; num_lv = 1), "only once")
        check_error(() -> fit_kernel_latent_gllvm(Y, K, g, 1; d = 2), "only once")
    end

    @testset "response, kernel and mapping" begin
        for y in (vec(Y), Y[:, 1:1], Y[1:0, :], string.(Y), fill(missing, size(Y)),
                  fill(NaN, size(Y)), fill(Inf, size(Y)))
            check_error(() -> fit_kernel_latent_gllvm(y, K, g, 1), "Y")
        end
        for k in (vec(K), zeros(0, 0), K[:, 1:1], string.(K), [1 missing; missing 1],
                  [1 NaN; 0 1], [1 0; Inf 1])
            check_error(() -> fit_kernel_latent_gllvm(Y, k, g, 1), "K")
        end
        check_error(() -> fit_kernel_latent_gllvm(Y, [1 0; 0.1 1], g, 1), "symmetric")
        for k in (ones(2, 2), [1 2; 2 1])
            check_error(() -> fit_kernel_latent_gllvm(Y, k, g, 1), "positive definite")
        end
        for ids in (nothing, missing, 1, "11112222", g[1:7], fill(true, 8),
                    fill(0, 8), fill(3, 8), fill(missing, 8), Float64.(g))
            check_error(() -> fit_kernel_latent_gllvm(Y, K, ids, 1), "groups")
        end
    end

    @testset "unsupported options" begin
        for (key, value) in ((:name, 1), (:unique, 1), (:unique, true), (:rho, missing),
                             (:rho, true), (:rho, NaN), (:rho, 0.5), (:family, :poisson),
                             (:family, missing), (:link, "log"), (:link, 1), (:offset, zeros(8)),
                             (:groups, g), (:rank, 1), (:sources, []))
            check_error(() -> fit_kernel_latent_gllvm(Y, K, g, 1; key => value), string(key))
        end
    end
end

end
