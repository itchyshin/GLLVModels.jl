# Convergence optimality & stability checks for the three scorecard routes where
# R's nlminb reported non-convergence under tightened rel.tol while Julia converged
# (Arc G3 parity audit: fam_nbinom2_k2, fam_ordinal_logit_s2, cov_binomial_x_s2).
# Verifies that Julia's `converged == true` is backed by a stationary point
# (small gradient norm), strictly positive-definite Hessian, no boundary hits,
# and stability under a tightened g_tol.
# The data are simulated here, not the scorecard's, and R is not run: these checks
# are about the Julia fits only and do not show why R stopped.
using Test, GLLVModels, Distributions, LinearAlgebra, Random

const _G3 = GLLVModels

function _g3_sim_nb2_k2(rng; p = 5, n = 140)
    β = collect(range(0.7, 1.3; length = p))
    Λ = hcat(collect(range(0.8, 0.3; length = p)),
             [0.0; collect(range(-0.5, 0.5; length = p - 1))])
    r_true = [1.5, 2.0, 2.5, 3.0, 3.5][1:p]
    Z = randn(rng, 2, n)
    η = β .+ Λ * Z
    Y = Matrix{Int}(undef, p, n)
    for t in 1:p, i in 1:n
        μ = exp(η[t, i])
        r = r_true[t]
        Y[t, i] = rand(rng, NegativeBinomial(r, r / (r + μ)))
    end
    return Y
end

function _g3_sim_ordinal_logit(rng; p = 5, n = 140)
    β = collect(range(-0.2, 0.3; length = p))
    Λ = reshape(collect(range(0.8, 0.3; length = p)), p, 1)
    cuts = (-0.8, 0.5, 1.6)
    Z = randn(rng, 1, n)
    η = β .+ Λ * Z
    Y = Matrix{Int}(undef, p, n)
    for t in 1:p, i in 1:n
        u = clamp(rand(rng), 1e-12, 1.0 - 1e-12)
        zstar = η[t, i] + log(u / (1.0 - u))
        Y[t, i] = zstar <= cuts[1] ? 1 : zstar <= cuts[2] ? 2 : zstar <= cuts[3] ? 3 : 4
    end
    return Y
end

function _g3_sim_binomial_x(rng; p = 5, n = 120)
    β = [-0.4, 0.1, 0.0, 0.3, 0.15]
    Λ = reshape(collect(range(0.9, 0.35; length = p)), p, 1)
    γ = 0.7
    x1 = randn(rng, n)
    Z = randn(rng, 1, n)
    X = zeros(Float64, p, n, 1)
    for t in 1:p, i in 1:n
        X[t, i, 1] = x1[i]
    end
    η = β .+ γ .* reshape(x1, 1, n) .+ Λ * Z
    Y = [Int(rand(rng) < 1.0 / (1.0 + exp(-η[t, i]))) for t in 1:p, i in 1:n]
    return Y, X
end

@testset "GLLVM convergence optimality parity (NB2 K=2, Ordinal Logit, Binomial+X)" begin
    @testset "NB2 K=2 per-species dispersion (fam_nbinom2_k2 route)" begin
        rng = MersenneTwister(25701)
        Y = _g3_sim_nb2_k2(rng)
        p, n = size(Y)
        K = 2
        rr = _G3.rr_theta_len(p, K)
        gidx = collect(1:p)
        X0 = zeros(Float64, p, n, 0)

        fit = fit_gllvm(Y; family = NegativeBinomial(), K = K, disp_group = :species)
        @test fit.converged === true
        @test isfinite(fit.loglik)
        @test all(!, fit.dispersion_boundary)
        @test all(>(0.0), fit.r_group)

        θ̂ = vcat(fit.β, _G3.pack_lambda(fit.Λ), log.(fit.r_group))
        grad_fn(θ) = _G3._nb_grouped_cov_negll_grad(
            Y, X0, θ, p, 0, K, rr, p, gidx, LogLink(), nothing, :observed, 100, 1e-9)
        g = grad_fn(θ̂)
        @test g !== nothing && all(isfinite, g)
        @test maximum(abs, g) <= 1e-5
        @test maximum(abs, g) / max(1.0, abs(fit.loglik)) < 1e-7

        H = _G3._fit_fd_hessian_from_gradient(grad_fn, θ̂)
        @test all(isfinite, H)
        @test eigmin(Symmetric(H)) > 0.0

        fit_tight = fit_gllvm(Y; family = NegativeBinomial(), K = K, disp_group = :species,
                              g_tol = 1e-8, newton_tol = 1e-11)
        @test fit_tight.converged === true
        @test abs(fit.loglik - fit_tight.loglik) < 1e-7
        @test isapprox(fit.Λ * fit.Λ', fit_tight.Λ * fit_tight.Λ'; rtol = 1e-4, atol = 1e-5)
    end

    @testset "Ordinal Logit per-trait cutpoints (fam_ordinal_logit_s2 route)" begin
        rng = MersenneTwister(24101)
        Y = _g3_sim_ordinal_logit(rng)
        p, n = size(Y)
        K = 1
        rr = _G3.rr_theta_len(p, K)

        fit = fit_ordinal_gllvm_pertrait(Y; K = K, link = LogitLink())
        @test fit.converged === true
        @test isfinite(fit.loglik)
        @test all(t -> issorted(fit.τ[t, 1:(fit.C[t] - 1)]), 1:p)

        ncut = sum(fit.C .- 2)
        ψ̂ = Float64[]
        for t in 1:p
            prev = 0.0
            for k in 2:(fit.C[t] - 1)
                push!(ψ̂, log(fit.τ[t, k] - prev))
                prev = fit.τ[t, k]
            end
        end
        θ̂ = vcat(fit.β, _G3.pack_lambda(fit.Λ), ψ̂)
        function negll_ord(θ)
            β = @view θ[1:p]
            Λ = _G3.unpack_lambda(@view(θ[(p + 1):(p + rr)]), p, K)
            τ = _G3._unpack_cutpoints_pertrait(@view(θ[(p + rr + 1):(p + rr + ncut)]), fit.C)
            return -_G3.ordinal_marginal_loglik_laplace_pertrait(
                Y, Λ, β, τ, fit.C; link = LogitLink(), maxiter = 100, tol = 1e-9)
        end
        g = _G3._fit_fd_gradient(negll_ord, θ̂)
        @test all(isfinite, g)
        @test maximum(abs, g) <= 2e-5
        @test maximum(abs, g) / max(1.0, abs(fit.loglik)) < 1e-7

        H = _G3._fit_fd_hessian(negll_ord, θ̂)
        @test all(isfinite, H)
        @test eigmin(Symmetric(H)) > 0.0

        fit_tight = fit_ordinal_gllvm_pertrait(Y; K = K, link = LogitLink(),
                                               g_tol = 1e-8, newton_tol = 1e-11)
        @test fit_tight.converged === true
        @test abs(fit.loglik - fit_tight.loglik) < 1e-7
        @test isapprox(fit.Λ * fit.Λ', fit_tight.Λ * fit_tight.Λ'; rtol = 1e-4, atol = 1e-5)
    end

    @testset "Binomial logit with shared covariate X (cov_binomial_x_s2 route)" begin
        rng = MersenneTwister(25201)
        Y, X = _g3_sim_binomial_x(rng)
        p, n = size(Y)
        K = 1
        rr = _G3.rr_theta_len(p, K)
        Nm = fill(1, p, n)

        fit = fit_gllvm_cov(Y; family = Binomial(), K = K, X = X)
        @test fit.converged === true
        @test isfinite(fit.loglik)
        @test fit.convergence.status === :converged
        @test fit.convergence.optimizer_finished === true
        @test fit.convergence.pd_hessian === true
        @test isempty(fit.convergence.boundary_params)
        @test fit.convergence.relative_gradient < 1e-7

        θ̂ = vcat(fit.β, fit.γ, _G3.pack_lambda(fit.Λ))
        grad_fn(θ) = _G3._cov_negll_grad(
            Binomial(), Y, Nm, X, θ, p, 1, K, rr, false, LogitLink(), nothing, 100, 1e-9, nothing)
        g = grad_fn(θ̂)
        @test g !== nothing && all(isfinite, g)
        @test maximum(abs, g) <= 1e-5

        H = _G3._fit_fd_hessian_from_gradient(grad_fn, θ̂)
        @test all(isfinite, H)
        @test eigmin(Symmetric(H)) > 0.0

        fit_tight = fit_gllvm_cov(Y; family = Binomial(), K = K, X = X,
                                  g_tol = 1e-8, newton_tol = 1e-11)
        @test fit_tight.converged === true
        @test abs(fit.loglik - fit_tight.loglik) < 1e-8
        @test maximum(abs, fit.β .- fit_tight.β) < 1e-5
        @test abs(fit.γ[1] - fit_tight.γ[1]) < 1e-5
        @test isapprox(fit.Λ * fit.Λ', fit_tight.Λ * fit_tight.Λ'; rtol = 1e-4, atol = 1e-5)
    end
end
