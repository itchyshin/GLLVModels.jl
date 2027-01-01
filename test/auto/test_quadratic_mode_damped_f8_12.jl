# `_quadratic_mode` took undamped Gauss–Newton steps and returned whatever z it held
# after `maxiter`. With the quadratic predictor's z-dependent Jacobian that iteration
# cycles or runs away, and `quadratic_loglik_site` returned a finite wrong value at the
# runaway z. `fit_quadratic_gllvm` then stopped below the linear fit it nests with
# `converged = true` (#1244). The search is now a damped Newton iteration with a
# convergence flag, and an uncertified site returns -Inf.
using Test
using GLLVModels
using Distributions: Poisson, logpdf
using LinearAlgebra
using Random

@testset "quadratic mode search is damped and certified" begin
    G = GLLVModels
    link = G.LogLink()

    # Brute-force log-marginal of one K = 1 Poisson site (trapezoid on a fine grid).
    function site_quadrature(y, Λ, D, β)
        zs = range(-9, 9; length = 20001); h = step(zs)
        tot = 0.0
        for z in zs
            η = β .+ Λ[:, 1] .* z .+ D[:, 1] .* z^2
            tot += h * exp(sum(logpdf.(Poisson.(exp.(η)), y)) - z^2 / 2) / sqrt(2π)
        end
        return log(tot)
    end
    grad_at(y, Λ, D, β, z) = begin
        η = β .+ Λ * z .+ D * (z .^ 2)
        J = Λ .+ 2 .* D .* z'
        J' * (y .- exp.(η)) .- z
    end

    @testset "sites: stationary mode, Laplace value near quadrature" begin
        rng = MersenneTwister(1)
        p = 6
        Λ = reshape(randn(rng, p) .* 0.5, p, 1); β = fill(0.5, p)
        nsite = 0; worst_gap = 0.0; worst_grad = 0.0
        for dscale in (0.0, -0.3, -0.8, -1.5), rep in 1:6
            D = reshape(fill(dscale, p) .+ 0.05 .* randn(rng, p), p, 1)
            z0 = randn(rng)
            y = [rand(rng, Poisson(exp(e))) for e in β .+ Λ[:, 1] .* z0 .+ D[:, 1] .* z0^2]
            z, ok = G._quadratic_mode_conv(Poisson(), y, ones(Int, p), Λ, D, β, link)
            @test ok
            @test G._quadratic_mode(Poisson(), y, ones(Int, p), Λ, D, β, link) == z
            worst_grad = max(worst_grad, maximum(abs, grad_at(y, Λ, D, β, z)))
            l = G.quadratic_loglik_site(Poisson(), y, ones(Int, p), Λ, D, β, link)
            worst_gap = max(worst_gap, abs(l - site_quadrature(y, Λ, D, β)))
            nsite += 1
        end
        @test nsite == 24
        @test worst_grad < 1e-6       # every returned z is a stationary point
        @test worst_gap < 5.0         # Laplace error only (2.3 at worst); main returned -2.7e9 at one site
    end

    @testset "the runaway site" begin
        # One site of the sweep above, written out: main's iterates ran to z ≈ 7.3e4.
        y = [2, 3, 2, 1, 6, 5]
        Λ = reshape([0.15, 0.19, -0.3, -0.005, -0.42, 0.16], 6, 1)
        D = reshape(fill(-0.3, 6), 6, 1); β = fill(0.5, 6)
        for Λs in (Λ, 2 .* Λ, -3 .* Λ), Ds in (D, 2 .* D, 0.2 .* D)
            z, ok = G._quadratic_mode_conv(Poisson(), y, ones(Int, 6), Λs, Ds, β, link)
            @test ok && abs(z[1]) < 10
            @test maximum(abs, grad_at(y, Λs, Ds, β, z)) < 1e-6
            l = G.quadratic_loglik_site(Poisson(), y, ones(Int, 6), Λs, Ds, β, link)
            @test abs(l - site_quadrature(y, Λs, Ds, β)) < 5.0
        end
    end

    @testset "an uncertified site is -Inf, not a finite value" begin
        y = [2, 3, 2, 1, 6, 5]
        Λ = reshape([0.15, 0.19, -0.3, -0.005, -0.42, 0.16], 6, 1)
        D = reshape(fill(-0.3, 6), 6, 1); β = fill(0.5, 6)
        # one iteration cannot certify this mode
        z, ok = G._quadratic_mode_conv(Poisson(), y, ones(Int, 6), Λ, D, β, link; maxiter = 1)
        @test !ok && all(isfinite, z)
        @test G.quadratic_loglik_site(Poisson(), y, ones(Int, 6), Λ, D, β, link; maxiter = 1) == -Inf
    end

    @testset "D = 0 still reduces to the linear Laplace marginal" begin
        rng = MersenneTwister(4)
        p, n, K = 5, 40, 2
        Λ = 0.5 .* randn(rng, p, K); β = 0.3 .+ 0.5 .* rand(rng, p)
        Y = [rand(rng, Poisson(exp(β[t] + 0.4 * randn(rng)))) for t in 1:p, s in 1:n]
        q = G.quadratic_marginal_loglik_laplace(Poisson(), Y, fill(1, p, n), Λ, zeros(p, K), β, link)
        l = G.marginal_loglik_laplace(Poisson(), Y, fill(1, p, n), Λ, β, link)
        @test q ≈ l atol = 1e-8
    end

    @testset "#1244 Poisson cell: the quadratic fit is not below the linear fit" begin
        rng = MersenneTwister(1000 * 2 + 10 * 5 + 400)
        n, p, K = 400, 5, 2
        β0 = rand(rng, p) .* 0.8 .+ 0.3; Λ0 = 0.5 .* randn(rng, p, 2); z = randn(rng, n, 2)
        Y = Float64.([rand(rng, Poisson(exp(x))) for x in β0 .+ Λ0 * z'])
        lin = fit_gllvm(Y; family = Poisson(), K = K)
        quad = fit_quadratic_gllvm(Y; family = Poisson(), K = K)
        @test lin.converged && quad.converged
        @test quad.loglik >= lin.loglik - 1e-6        # main: -3806.43 against -3782.96
    end
end
