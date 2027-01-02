using Test, GLLVModels, LinearAlgebra
import ForwardDiff

@testset "Gaussian source likelihood with replicated units" begin
    @testset "Exact Gaussian ML and REML reference with near-noiseless pairs" begin
        means = [-1.25, -0.25, 0.75, 1.75]
        noise = 2.0^-28
        Y = reshape(vec(hcat(means .- noise, means .+ noise)'), 1, :)
        groups = repeat(1:4; inner = 2)
        source = SourceCovariance(Matrix{Float64}(I, 4, 4); groups, mode = :indep)
        beta = 0.25
        # Base R dnorm on the orthonormal sum and difference of each pair.
        # The single intercept has information 8/(2*tau^2 + sigma^2).
        for (sigma, ml, reml) in (
            (0.25, -5.6389122849061302, -5.301549156604298),
            (noise, 62.448394493328173, 62.785757621630005),
            (sqrt(2) * noise, 63.062100132208293, 63.399463260510124),
        )
            source_variance = 1.25 - sigma^2 / 2
            params = [beta, log(source_variance) / 2]
            objective(t) = GLLVModels._gaussian_sources_nll(Y, [source], t)
            ll = -objective([params; log(sigma)])
            @test ll ≈ ml atol = 1e-10 rtol = 0
            @test ll + (log(2π) - log(8 / 2.5)) / 2 ≈ reml atol = 1e-10 rtol = 0
            @test -GLLVModels._gaussian_sources_nll(Y, [source], params;
                                                    sigma_eps_fixed = sigma) ≈ ml atol = 1e-10 rtol = 0
        end

        sigma_ml = sqrt(2) * noise
        start = [beta, log(1.25) / 2, log(sigma_ml)]
        fit = fit_gaussian_sources(Y; sources = [source], start)
        @test fit.converged
        @test fit.hessian_positive_definite
        @test fit.beta ≈ [beta] atol = 1e-10 rtol = 0
        @test fit.sigma_eps ≈ sigma_ml rtol = 1e-8
        @test only(only(fit.trait_covariances)) ≈ 1.25 rtol = 1e-8
        @test loglikelihood(fit) ≈ 63.062100132208293 atol = 1e-10 rtol = 0
        @test nobs(fit) == length(Y)
        @test dof(fit) == length(start)

        projection = copy(source.projection)
        for i in 2:2:length(groups), k in 1:4
            projection[i, k] == 0 && (projection[i, k] = -0.0)
        end
        signed_zero = SourceCovariance(source.covariance, projection; mode = :indep)
        @test -GLLVModels._gaussian_sources_nll(Y, [signed_zero], start) ≈ loglikelihood(fit) atol = 1e-10 rtol = 0

        for (shift, scale) in ((2.0^16, 1.0), (0.0, 128.0))
            transformed = [shift + scale * start[1]; start[2:3] .+ log(scale)]
            ll = -GLLVModels._gaussian_sources_nll(shift .+ scale .* Y, [source], transformed)
            @test ll ≈ loglikelihood(fit) - length(Y) * log(scale) atol = 1e-10 rtol = 0
        end
    end

    @testset "Replicated Gaussian fit against gllvmTMB" begin
        # gllvmTMB 0.8.0: y ~ 0 + trait + indep(0 + trait | unit),
        # with three measurements per unit and shared observation variance.
        means = [-1.25 -0.25 0.75 1.75; 0.25 1.5 -1.0 0.0]
        within = [-0.2 0.05 0.15; -0.15 -0.05 0.2]
        groups = repeat(1:4; inner = 3)
        Y = means[:, groups] + repeat(within, 1, 4)
        source = SourceCovariance(Matrix{Float64}(I, 4, 4); groups, mode = :indep)
        fit = fit_gaussian_sources(Y; sources = [source])
        @test fit.converged
        @test loglikelihood(fit) ≈ -11.01919660616588 atol = 1e-8 rtol = 0

        # Evaluate Julia's ML likelihood at the exact REML variance components.
        # One intercept per trait gives a diagonal fixed-effect information matrix.
        beta = vec(sum(means; dims = 2)) / 4
        sigma2 = sum(abs2, within) / 4
        between_var = vec(sum(abs2, means .- beta; dims = 2))
        tau2_reml = (between_var .- sigma2) / 3
        params = [beta; log.(tau2_reml) ./ 2; log(sigma2) / 2]
        ml = -GLLVModels._gaussian_sources_nll(Y, [source], params)
        restricted = ml + sum(log(2π) .- log.(12 ./ between_var)) / 2
        @test restricted ≈ -10.43507407529355 atol = 1e-8 rtol = 0
    end

    @testset "Unequal replicate counts and a within-group fixed slope" begin
        groups1 = [2, 1, 2, 3, 2, 1]
        groups2 = [1, 2, 1, 2, 1, 1]  # source 2 separates units 2 and 6
        C1 = [1.0 0.3 -0.1; 0.3 1.2 0.25; -0.1 0.25 1.1]
        C2 = [1.4 0.25; 0.25 1.1]
        s1 = SourceCovariance(C1; groups = groups1, mode = :dep, name = :a)
        s2 = SourceCovariance(C2; groups = groups2, mode = :indep, name = :b)
        Y = [0.1 -0.8 0.7 0.2 -0.2 0.9; 0.5 0.4 -0.6 -1.2 0.3 0.1]
        X = hcat(ones(12), [-0.5, 0.0, 0.3, -0.1, 0.2, 0.6, -1.0, 0.5, 0.7, 0.1, -0.6, 0.9])
        θ = [0.2, -0.3, 0.6, 0.2, 0.7, log(0.3), log(0.45), log(0.2)]
        objective(t) = GLLVModels._gaussian_sources_nll(Y, [s1, s2], t; X)
        function dense_nll(t)
            L = [t[3] zero(t[3]); t[5] t[4]]
            V = kron(C1[groups1, groups1], L * L') +
                kron(C2[groups2, groups2], Diagonal(exp.(2 .* t[6:7]))) +
                exp(2t[8]) * I
            r = vec(Y) - X * t[1:2]
            F = cholesky(Symmetric(V))
            return (length(Y) * log(2π) + logdet(F) + sum(abs2, F.L \ r)) / 2
        end
        @test objective(θ) ≈ dense_nll(θ) atol = 1e-10 rtol = 0
        @test ForwardDiff.gradient(objective, θ) ≈ ForwardDiff.gradient(dense_nll, θ) atol = 1e-9 rtol = 0
        @test ForwardDiff.hessian(objective, θ) ≈ ForwardDiff.hessian(dense_nll, θ) atol = 1e-8 rtol = 0
        order = [5, 4, 2, 1, 6, 3]
        rows = vec(reshape(1:12, 2, :)[:, order])
        reordered = [
            SourceCovariance(C2; groups = groups2[order], mode = :indep, name = :b),
            SourceCovariance(C1; groups = groups1[order], mode = :dep, name = :a),
        ]
        @test GLLVModels._gaussian_sources_nll(Y[:, order], reordered,
            θ[[1, 2, 6, 7, 3, 4, 5, 8]]; X = X[rows, :]) ≈ dense_nll(θ) atol = 1e-10 rtol = 0
    end
end
