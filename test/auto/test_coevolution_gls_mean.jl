using GLLVModels, Test, Random, LinearAlgebra

# fit_coevolution_gaussian and fit_coevolution_blockna used to assume mean zero:
# nothing refused un-centred data, and `Y .+ 100` returned converged = true with a
# very different logLik and sigma. Each trait now has a free mean, estimated by GLS
# under the species kernel and profiled out of the matrix-normal likelihood
# (maximum likelihood, not REML). The GLS mean does not depend on the trait
# covariance in the complete-data fit, and does in the block-NA fit.

@testset "coevolution fitters estimate a GLS trait mean (profiled out)" begin
    decay(p, c) = [exp(-c * abs(i - j)) for i in 1:p, j in 1:p]
    n_H, n_P = 14, 14
    W = [exp(-abs(i - j) / 3) for i in 1:n_H, j in 1:n_P]
    K = Matrix(make_cross_kernel(decay(n_H, 0.4), decay(n_P, 0.4), W; rho = 0.5))
    n = size(K, 1)
    T_H, T_P = 2, 2
    T = T_H + T_P
    rng = MersenneTwister(4)
    Λ = [1.0 0.0; 0.5 0.8; 0.7 0.3; -0.3 0.9]
    Y = cholesky(Symmetric(Λ * Λ' + 0.3^2 * I)).L * randn(rng, T, n) * cholesky(Symmetric(K)).U
    shift = [100.0, -50.0, 3.0, 7.0]

    @testset "fit_coevolution_gaussian: shifting a trait changes only its mean" begin
        for d in (1, 2)
            a = fit_coevolution_gaussian(Y, K; d = d)
            for sh in (fill(100.0, T), shift)
                b = fit_coevolution_gaussian(Y .+ sh, K; d = d)
                @test a.converged && b.converged
                @test b.logLik ≈ a.logLik atol = 1e-6
                @test b.σ ≈ a.σ rtol = 1e-6
                @test b.Λ * b.Λ' ≈ a.Λ * a.Λ' atol = 1e-6
                @test b.mu ≈ a.mu .+ sh atol = 1e-8
            end
        end
    end

    @testset "fit_coevolution_gaussian: logLik is the dense profile ML value" begin
        res = fit_coevolution_gaussian(Y .+ shift, K; d = 2)
        Σ_T = res.Λ * res.Λ' + res.σ^2 * I
        Σf = Symmetric(kron(K, Σ_T))
        cf = cholesky(Σf)
        X = kron(ones(n), Matrix{Float64}(I, T, T))
        v = vec(Y .+ shift)
        μ̂ = (X' * (cf \ X)) \ (X' * (cf \ v))
        r = v - X * μ̂
        dense = -0.5 * (T * n * log(2π) + logdet(cf) + dot(r, cf \ r))
        @test res.logLik ≈ dense atol = 1e-6
        @test res.mu ≈ μ̂ atol = 1e-8
        # the GLS mean maximises the likelihood over mu: moving it lowers the density
        for k in 1:T
            μp = copy(μ̂); μp[k] += 0.05
            rp = v - X * μp
            @test -0.5 * (T * n * log(2π) + logdet(cf) + dot(rp, cf \ rp)) < dense
        end
    end

    @testset "fit_coevolution_blockna: shifting a trait changes only its mean" begin
        A_H = K[1:n_H, 1:n_H]; A_P = K[(n_H + 1):n, (n_H + 1):n]; K_HP = K[1:n_H, (n_H + 1):n]
        Y_HH = Y[1:T_H, 1:n_H]; Y_PP = Y[(T_H + 1):T, (n_H + 1):n]
        a = fit_coevolution_blockna(Y_HH, Y_PP, A_H, A_P, K_HP; d = 1)
        for sh in (fill(100.0, T), shift)
            b = fit_coevolution_blockna(Y_HH .+ sh[1:T_H], Y_PP .+ sh[(T_H + 1):T],
                                        A_H, A_P, K_HP; d = 1)   # threw PosDefException on main
            @test a.converged && b.converged
            @test b.logLik ≈ a.logLik atol = 1e-5
            @test b.σ ≈ a.σ rtol = 1e-4
            @test b.Λ * b.Λ' ≈ a.Λ * a.Λ' atol = 1e-4
            @test b.mu ≈ a.mu .+ sh atol = 1e-6
        end
    end

    @testset "fit_coevolution_blockna: logLik is the dense profile ML value" begin
        A_H = K[1:n_H, 1:n_H]; A_P = K[(n_H + 1):n, (n_H + 1):n]; K_HP = K[1:n_H, (n_H + 1):n]
        Y_HH = Y[1:T_H, 1:n_H] .+ shift[1:T_H]; Y_PP = Y[(T_H + 1):T, (n_H + 1):n] .+ shift[(T_H + 1):T]
        res = fit_coevolution_blockna(Y_HH, Y_PP, A_H, A_P, K_HP; d = 1)
        Σ_T = res.Λ * res.Λ' + res.σ^2 * I
        M = GLLVModels._blockna_cov(Σ_T, A_H, A_P, K_HP, T_H, T_P)
        cf = cholesky(Symmetric(M))
        v = vcat(vec(Y_HH), vec(Y_PP))
        X = zeros(length(v), T)                       # trait t repeated over the species that carry it
        for i in 1:n_H, t in 1:T_H;  X[(i - 1) * T_H + t, t] = 1; end
        for i in 1:n_P, t in 1:T_P;  X[n_H * T_H + (i - 1) * T_P + t, T_H + t] = 1; end
        μ̂ = (X' * (cf \ X)) \ (X' * (cf \ v))
        r = v - X * μ̂
        dense = -0.5 * (length(v) * log(2π) + logdet(cf) + dot(r, cf \ r))
        @test res.logLik ≈ dense atol = 1e-6
        @test res.mu ≈ μ̂ atol = 1e-6
    end
end
