using GLLVModels, Test, Random, Distributions, Statistics

@testset "Variational (VA) marginal — Gamma" begin
    @testset "Λ=0 reduces to independent Gamma loglik (exact)" begin
        Random.seed!(310)
        p, K, n = 6, 2, 40
        α = 3.0
        β = 0.3 .* randn(p) .+ 0.5
        Y = [rand(Gamma(α, exp(β[t]) / α)) for t in 1:p, s in 1:n]
        va = GLLVModels.gamma_marginal_loglik_va(Y, zeros(p, K), β, α)
        ref = 0.0
        for t in 1:p, s in 1:n
            ref += logpdf(Gamma(α, exp(β[t]) / α), Y[t, s])
        end
        @test va ≈ ref atol = 1e-8
    end

    @testset "ELBO is a lower bound on the exact marginal, and tight (K=1)" begin
        Random.seed!(311)
        p = 6
        α = 4.0
        β = 0.3 .* randn(p) .+ 0.5
        Λ = reshape(0.4 .* randn(p), p, 1)
        ztrue = randn()
        y = [rand(Gamma(α, exp(β[t] + Λ[t, 1] * ztrue) / α)) for t in 1:p]
        Y = reshape(y, p, 1)
        va = GLLVModels.gamma_marginal_loglik_va(Y, Λ, β, α)

        zs = range(-10, 10; length = 8001); dz = step(zs)
        marg = 0.0
        for z in zs
            lp = 0.0
            for t in 1:p
                μ = exp(β[t] + Λ[t, 1] * z)
                lp += logpdf(Gamma(α, μ / α), y[t])
            end
            marg += exp(lp) * pdf(Normal(), z) * dz
        end
        quad = log(marg)

        @test va ≤ quad + 1e-4                  # ELBO ≤ log-marginal (Jensen / KL ≥ 0)
        @test isapprox(va, quad; atol = 0.3)    # and tight
    end

    @testset "analytic inner gradient matches central finite difference" begin
        Random.seed!(312)
        p, K = 5, 2
        α = 3.0
        β = 0.3 .* randn(p) .+ 0.5
        Λ = 0.4 .* randn(p, K)
        Λ2 = Λ .^ 2
        y = [rand(Gamma(α, exp(β[t]) / α)) for t in 1:p]
        negelbo(ψ) = -GLLVModels._va_site_gamma_elbo(ψ, y, Λ, Λ2, β, α)
        h = 1e-6
        for _ in 1:3
            ψ = randn(2K)
            G = zeros(2K)
            GLLVModels._va_site_gamma_grad!(G, ψ, y, Λ, Λ2, β, α)
            for i in 1:(2K)
                ψp = copy(ψ); ψp[i] += h
                ψm = copy(ψ); ψm[i] -= h
                fd = (negelbo(ψp) - negelbo(ψm)) / (2h)
                @test isapprox(G[i], fd; atol = 1e-5)
            end
        end
    end
end

@testset "Gamma variational fixed-effect Wald report" begin
    rng = MersenneTwister(17594)
    n = 140
    intercept = [0.25, 0.45, 0.05, -0.25, 0.35]
    loading = [0.43, -0.45, 0.53, 0.37, -0.32]
    shape = [2.1, 6.0, 3.4, 7.5, 4.4]
    eta = intercept .+ loading * randn(rng, n)'
    Y = [rand(rng, Gamma(shape[j], exp(eta[j, i]) / shape[j]))
         for j in eachindex(shape), i in 1:n]
    data = (; unit = 1:n, a = Y[1, :], b = Y[2, :], c = Y[3, :],
            d = Y[4, :], e = Y[5, :])
    fit = gllvm(:(responses(a, b, c, d, e) ~ 1 + latent(1 | unit, d = 1, unique = false)),
                data; unit = :unit, family = Gamma(), integration = :va)
    @test fit.fit.converged
    report = vcov(fit; format = :report)
    @test report.calibrated === false
    @test report.covariance.rownames == ["traita", "traitb", "traitc", "traitd", "traite"]
    @test size(report.covariance) == (5, 5)
    @test all(isfinite, Matrix(report.covariance))
    intervals = confint(fit; parm = [3, 1, 3], level = 0.9)
    @test intervals.rownames == ["traitc", "traita", "traitc"]
    @test Matrix(intervals)[1, :] == Matrix(intervals)[3, :]
end
