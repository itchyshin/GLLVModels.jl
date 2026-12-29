using GLLVModels, Test, Random, Distributions, Statistics, LinearAlgebra

@testset "Variational (VA) marginal — Beta" begin
    @testset "Λ=0 reduces to independent Beta loglik (exact)" begin
        Random.seed!(400)
        p, K, n = 6, 2, 40
        φ = 8.0
        β = 0.3 .* randn(p) .+ 0.2
        μ = [1.0 / (1.0 + exp(-β[t])) for t in 1:p]
        Y = [rand(Beta(μ[t] * φ, (1 - μ[t]) * φ)) for t in 1:p, s in 1:n]
        va = GLLVModels.beta_marginal_loglik_va(Y, zeros(p, K), β, φ)
        ref = 0.0
        for t in 1:p, s in 1:n
            ref += logpdf(Beta(μ[t] * φ, (1 - μ[t]) * φ), Y[t, s])
        end
        @test va ≈ ref atol = 1e-8
    end

    @testset "analytic inner gradient matches central finite difference" begin
        Random.seed!(410)
        p, K = 5, 2
        φ = 10.0
        β = 0.3 .* randn(p) .+ 0.2
        Λ = reshape(0.4 .* randn(p * K), p, K)
        Λ2 = Λ .^ 2
        μ = [1.0 / (1.0 + exp(-β[t])) for t in 1:p]
        y = [rand(Beta(μ[t] * φ, (1 - μ[t]) * φ)) for t in 1:p]   # y ∈ (0,1)
        x, w = GLLVModels._gauss_hermite(20)
        f(ψ) = -GLLVModels._va_site_beta_elbo(ψ, y, Λ, Λ2, β, φ, x, w)
        h = 1e-6
        for _ in 1:3
            ψ = 0.5 .* randn(2K)
            G = zeros(2K)
            GLLVModels._va_site_beta_grad!(G, ψ, y, Λ, Λ2, β, φ, x, w)
            fd = zeros(2K)
            for i in 1:2K
                ψp = copy(ψ); ψp[i] += h
                ψm = copy(ψ); ψm[i] -= h
                fd[i] = (f(ψp) - f(ψm)) / (2h)
            end
            @test isapprox(G, fd; atol = 1e-5)
        end
    end

    @testset "ELBO is a lower bound on the exact marginal, and tight (K=1)" begin
        Random.seed!(401)
        p = 6
        φ = 10.0
        β = 0.3 .* randn(p) .+ 0.2
        Λ = reshape(0.4 .* randn(p), p, 1)
        ztrue = randn()
        y = Vector{Float64}(undef, p)
        for t in 1:p
            μt = 1.0 / (1.0 + exp(-(β[t] + Λ[t, 1] * ztrue)))
            y[t] = rand(Beta(μt * φ, (1 - μt) * φ))
        end
        Y = reshape(y, p, 1)
        va = GLLVModels.beta_marginal_loglik_va(Y, Λ, β, φ)

        # exact single-site marginal by dense quadrature over the latent z ~ N(0,1)
        zs = range(-10, 10; length = 8001); dz = step(zs)
        marg = 0.0
        for z in zs
            lp = 0.0
            for t in 1:p
                μ = 1.0 / (1.0 + exp(-(β[t] + Λ[t, 1] * z)))
                lp += logpdf(Beta(μ * φ, (1 - μ) * φ), y[t])
            end
            marg += exp(lp) * pdf(Normal(), z) * dz
        end
        quad = log(marg)

        @test va ≤ quad + 1e-4                  # ELBO ≤ log-marginal (Jensen / KL ≥ 0)
        @test isapprox(va, quad; atol = 0.3)    # and tight
    end

    @testset "envelope-theorem outer gradient matches finite difference" begin
        Random.seed!(414)
        p, K, n = 4, 2, 40
        φ = 10.0
        β = 0.3 .* randn(p) .+ 0.2
        Λ = reshape(0.4 .* randn(p * K), p, K)
        Y = Matrix{Float64}(undef, p, n)
        for s in 1:n
            z = randn(K)
            for t in 1:p
                μ = 1.0 / (1.0 + exp(-(β[t] + dot(Λ[t, :], z))))
                Y[t, s] = rand(Beta(μ * φ, (1 - μ) * φ))
            end
        end
        rr = GLLVModels.rr_theta_len(p, K)

        # θ near a warm start: empirical logit-mean intercepts + SVD loadings + log φ₀.
        link = GLLVModels.LogitLink()
        Zemp = [GLLVModels.linkfun(link, clamp(Y[t, i], 1e-6, 1 - 1e-6)) for t in 1:p, i in 1:n]
        β0 = vec(sum(Zemp; dims = 2)) ./ n
        Zc = Zemp .- β0
        Fsvd = svd(Zc)
        kk = min(K, length(Fsvd.S))
        Λ0 = zeros(p, K)
        for j in 1:kk
            Λ0[:, j] = Fsvd.U[:, j] .* (Fsvd.S[j] / sqrt(n))
        end
        θ = vcat(β0, GLLVModels.pack_lambda(Λ0), log(10.0))

        x, w = GLLVModels._gauss_hermite(20)
        β_ = θ[1:p]
        Λ_ = GLLVModels.unpack_lambda(θ[(p + 1):(p + rr)], p, K)
        Λ2_ = Λ_ .^ 2
        φ_ = exp(θ[p + rr + 1])
        _, M, V = GLLVModels._va_beta_solve_all(Y, Λ_, Λ2_, β_, φ_, x, w)
        G = zeros(length(θ))
        GLLVModels._va_beta_outer_grad!(G, Y, Λ_, Λ2_, β_, φ_, M, V, x, w)

        f(θv) = -GLLVModels.beta_marginal_loglik_va(Y,
                    GLLVModels.unpack_lambda(θv[(p + 1):(p + rr)], p, K),
                    θv[1:p], exp(θv[p + rr + 1]))
        h = 1e-5
        fd = zeros(length(θ))
        for i in eachindex(θ)
            θp = copy(θ); θp[i] += h
            θm = copy(θ); θm[i] -= h
            fd[i] = (f(θp) - f(θm)) / (2h)
        end
        @test isapprox(G, fd; atol = 1e-3)
    end
end

include("variational_beta_cell_checks.jl")
