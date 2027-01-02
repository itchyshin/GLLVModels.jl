# Issue #1244: fit_quadratic_gllvm nests the linear GLLVM at D = 0, so multi-start
# including the fitted nested linear model (D = 0) must keep the higher log-likelihood
# and never report `converged = true` below the nested linear baseline.
using Test
using GLLVModels
using Distributions: Beta, Binomial, Gamma, NegativeBinomial, Normal, Poisson, quantile
using LinearAlgebra
using Random

@testset "#1244 quadratic multi-start and exact nesting" begin
    G = GLLVModels

    @testset "linear warm-start packing helper" begin
        p, K = 4, 2
        β = [0.2, 0.5, -0.1, 0.8]
        Λ = [0.6 0.0; -0.3 0.4; 0.2 -0.5; 0.1 0.3]
        rr = G.rr_theta_len(p, K)

        # No-dispersion fit (Poisson)
        pf = G.PoissonFit(β, Λ, G.LogLink(), -50.0, true, 12, nothing, Float64[],
                          :fisher, nothing, nothing, nothing, nothing, nothing)
        θp = G._quadratic_linear_start_theta(pf, p, K, false)
        @test θp !== nothing
        @test length(θp) == p + rr + p * K
        @test θp[1:p] == β
        @test G.unpack_lambda(θp[(p + 1):(p + rr)], p, K) == Λ
        @test all(iszero, θp[(p + rr + 1):(p + rr + p * K)])

        # Dispersion fits (NB2, Beta, Gamma, NB1)
        for (fit_obj, disp_expected) in (
                (G.NBFit(β, Λ, 3.5, G.LogLink(), -50.0, true, 10), 3.5),
                (G.BetaFit(β, Λ, 8.0, G.LogitLink(), -50.0, true, 10), 8.0),
                (G.GammaFit(β, Λ, 2.5, G.LogLink(), -50.0, true, 10), 2.5),
                (G.NB1Fit(β, Λ, 1.8, G.LogLink(), -50.0, true, 10), 1.8))
            θd = G._quadratic_linear_start_theta(fit_obj, p, K, true)
            @test θd !== nothing
            @test length(θd) == p + rr + p * K + 1
            @test exp(θd[end]) ≈ disp_expected atol = 1e-12
            @test all(iszero, θd[(p + rr + 1):(p + rr + p * K)])
        end

        # Non-lower-triangular Λ is rotated without changing ΛΛ'
        Λ_full = [0.6 0.25; -0.3 0.4; 0.2 -0.5; 0.1 0.3]
        pf_rot = G.PoissonFit(β, Λ_full, G.LogLink(), -50.0, true, 12, nothing, Float64[],
                              :fisher, nothing, nothing, nothing, nothing, nothing)
        θ_rot = G._quadratic_linear_start_theta(pf_rot, p, K, false)
        @test θ_rot !== nothing
        Λ_unpacked = G.unpack_lambda(θ_rot[(p + 1):(p + rr)], p, K)
        @test Λ_unpacked * Λ_unpacked' ≈ Λ_full * Λ_full' atol = 1e-12

        # K = 0
        pf0 = G.PoissonFit(β, zeros(p, 0), G.LogLink(), -50.0, true, 5, nothing, Float64[],
                           :fisher, nothing, nothing, nothing, nothing, nothing)
        θ0 = G._quadratic_linear_start_theta(pf0, p, 0, false)
        @test θ0 == β

        # Invalid linear fits return `nothing`
        @test G._quadratic_linear_start_theta(nothing, p, K, false) === nothing
        pf_bad_ll = G.PoissonFit(β, Λ, G.LogLink(), -Inf, false, 0, nothing, Float64[],
                                 :fisher, nothing, nothing, nothing, nothing, nothing)
        @test G._quadratic_linear_start_theta(pf_bad_ll, p, K, false) === nothing
        nf_bad_disp = G.NBFit(β, Λ, 0.0, G.LogLink(), -50.0, true, 10)
        @test G._quadratic_linear_start_theta(nf_bad_disp, p, K, true) === nothing
        nf_nan_disp = G.NBFit(β, Λ, NaN, G.LogLink(), -50.0, true, 10)
        @test G._quadratic_linear_start_theta(nf_nan_disp, p, K, true) === nothing
    end

    @testset "candidate comparison helper" begin
        c(ll, conv) = (ll = ll, conv = conv)
        tol = 1e-4
        # Strictly higher loglik wins beyond tie_tol
        @test G._quadratic_better_candidate(c(-3777.55, true), c(-3806.43, false), tol)
        @test G._quadratic_better_candidate(c(-3777.55, true), c(-3782.96, true), tol)
        @test !G._quadratic_better_candidate(c(-3782.96, true), c(-3775.00, false), tol)
        @test G._quadratic_better_candidate(c(-3775.00, false), c(-3782.96, true), tol)
        # Finite beats non-finite
        @test G._quadratic_better_candidate(c(-100.0, false), c(-Inf, false), tol)
        @test !G._quadratic_better_candidate(c(-Inf, true), c(-100.0, false), tol)
        @test !G._quadratic_better_candidate(c(NaN, true), c(-100.0, false), tol)
        # Within tie_tol, converged wins; equal convergence prefers strictly higher loglik
        @test G._quadratic_better_candidate(c(-100.0 - 5e-5, true), c(-100.0, false), tol)
        @test !G._quadratic_better_candidate(c(-100.0 + 5e-5, false), c(-100.0, true), tol)
        @test G._quadratic_better_candidate(c(-100.0 + 1e-6, true), c(-100.0, true), tol)
        @test !G._quadratic_better_candidate(c(-100.0, true), c(-100.0, true), tol)
    end

    @testset "issue #1244 Poisson 400x5 seed 2 K=2 respects nesting" begin
        rng = MersenneTwister(1000 * 2 + 10 * 5 + 400)
        n, p, K = 400, 5, 2
        β0 = rand(rng, p) .* 0.8 .+ 0.3
        Λ0 = 0.5 .* randn(rng, p, K)
        z = randn(rng, n, K)
        Y = Float64.([rand(rng, Poisson(exp(x))) for x in β0 .+ Λ0 * z'])

        lin = fit_gllvm(Y; family = Poisson(), K = K)
        quad = fit_quadratic_gllvm(Y; family = Poisson(), K = K)
        @test lin.converged && quad.converged
        @test quad.loglik >= lin.loglik - 1e-6

        # Packed linear start evaluates identically to lin.loglik at D = 0
        θ_lin = G._quadratic_linear_start_theta(lin, p, K, false)
        @test θ_lin !== nothing
        rr = G.rr_theta_len(p, K)
        ll_at_lin = G.quadratic_marginal_loglik_laplace(
            Poisson(), Y, ones(Int, p, n),
            G.unpack_lambda(θ_lin[(p + 1):(p + rr)], p, K),
            zeros(p, K), θ_lin[1:p], G.LogLink())
        @test ll_at_lin ≈ lin.loglik atol = 1e-6
    end

    @testset "multi-family K=2 nesting invariant" begin
        lg(x) = 1 / (1 + exp(-x))
        function sim_cell(family, n, p, K, seed, curvature)
            rng = Xoshiro(seed, 2, 3, 4)
            foreach(_ -> rand(rng), 1:20)
            normal(d...) = quantile.(Normal(), rand(rng, d...))
            β = rand(rng, p) .* 0.8 .+ 0.3
            Λ = 0.5 .* normal(p, K)
            z = normal(n, K)
            η = β .+ Λ * z' .+ curvature .* sum(abs2, z; dims = 2)'
            law(x) = family isa Poisson ? Poisson(exp(x)) :
                     family isa NegativeBinomial ? NegativeBinomial(3, 3 / (3 + exp(x))) :
                     family isa Gamma ? Gamma(3, exp(x) / 3) :
                     family isa Beta ? Beta(8lg(x - 0.7), 8(1 - lg(x - 0.7))) :
                     Binomial(8, lg(x - 0.7))
            Y = Float64.(quantile.(law.(η), rand(rng, p, n)))
            return family isa Beta ? clamp.(Y, 1e-4, 1 - 1e-4) : Y
        end

        cases = (
            ("Poisson K=2 curved", Poisson(), sim_cell(Poisson(), 40, 4, 2, 37, -0.15), nothing,
             (Y, N) -> fit_poisson_gllvm(Y; K = 2)),
            ("Gamma K=2 linear", Gamma(), sim_cell(Gamma(), 40, 5, 2, 4, 0.0), nothing,
             (Y, N) -> fit_gamma_gllvm(Y; K = 2)),
            ("NB2 K=2 linear", NegativeBinomial(), sim_cell(NegativeBinomial(), 40, 4, 2, 7, 0.0), nothing,
             (Y, N) -> fit_nb_gllvm(Int.(Y); K = 2)),
            ("Beta K=2 linear", Beta(), sim_cell(Beta(), 40, 4, 2, 5, 0.0), nothing,
             (Y, N) -> fit_beta_gllvm(Y; K = 2)),
            ("Binomial K=2 linear", Binomial(), sim_cell(Binomial(), 40, 4, 2, 9, 0.0), fill(8, 4, 40),
             (Y, N) -> fit_binomial_gllvm(Int.(Y); K = 2, N = N)),
        )
        for (label, family, Y, N, linear_fn) in cases
            @testset "$label" begin
                lin = linear_fn(Y, N)
                quad = fit_quadratic_gllvm(Y; family = family, K = 2, N = N)
                @test isfinite(quad.loglik)
                @test quad.loglik >= lin.loglik - 1e-4
                @test !(quad.loglik < lin.loglik - 1e-4 && quad.converged)
            end
        end
    end

    @testset "quadratic DGP improves over nested linear fit" begin
        rng = MersenneTwister(124402)
        p, K, n = 6, 1, 80
        β = log.(fill(5.0, p))
        Λ = reshape(0.4 .* randn(rng, p), p, K)
        D = reshape(-0.20 .* (0.7 .+ 0.6 .* rand(rng, p)), p, K)
        Z = randn(rng, n, K)
        Y = [rand(rng, Poisson(exp(β[t] + Λ[t, 1] * Z[s, 1] + D[t, 1] * Z[s, 1]^2)))
             for t in 1:p, s in 1:n]
        lin = fit_poisson_gllvm(Y; K = K)
        quad = fit_quadratic_gllvm(Y; family = Poisson(), K = K)
        @test lin.converged && quad.converged
        @test quad.loglik > lin.loglik
    end
end
