using Test, GLLVModels, LinearAlgebra
using Distributions: Poisson
using ForwardDiff, Optim
using SpecialFunctions: loggamma

# The missing-predictor Laplace marginal integrates (z, x_missing) at their joint mode. The
# mode solvers `_mode_xs` / `_mode_mi` took full Newton steps with no step control. For a
# site whose counts sit far above exp(β) the first step from z = 0 is several hundred, every
# later η is evaluated at the ±30 clamp, and 100 iterations cannot walk back: the solver
# returned η of about 894 where the mode has η of about 8, and the site's marginal was
# -5.3e13 instead of about -130. The reference is the same Laplace formula written out here
# for Poisson, at a mode found by Optim's Newton from a start near the answer.
function _f817_laplace_ref(y, β, Λ, b, m, P)
    K = size(Λ, 2); q = length(b)
    negpost(u) = begin
        z = u[1:K]; x = u[(K + 1):(K + q)]
        η = β .+ dot(b, x) .+ Λ * z
        -sum(y .* η .- exp.(η)) + 0.5 * dot(z, z) + 0.5 * dot(x .- m, P * (x .- m))
    end
    u0 = vcat(fill((log(sum(y) / length(y)) - sum(β) / length(β)) / 2, K), m)
    res = Optim.optimize(negpost, u0, Optim.Newton(), Optim.Options(g_tol = 1e-12, iterations = 500);
                         autodiff = :forward)
    û = Optim.minimizer(res)
    H = ForwardDiff.hessian(negpost, û)
    return -negpost(û) - sum(loggamma.(y .+ 1.0)) + 0.5 * logdet(P) - 0.5 * logdet(H), û
end

@testset "missing-predictor Laplace mode: no overshoot into the η clamp" begin
    G = GLLVModels
    p = 5
    Λ = ones(p, 1); β = fill(1.0, p); ones_n = ones(Int, p)

    @testset "scalar predictor, counts about $scale" for scale in (30, 300, 3000, 30000)
        y = round.(Int, scale .* [1.0, 0.8, 0.9, 1.1, 0.95])
        ref, û = _f817_laplace_ref(y, β, Λ, [0.5], [0.0], fill(1.0, 1, 1))
        val = G.laplace_loglik_site_xs(Poisson(), y, ones_n, Λ, β, G.LogLink();
                                       x_obs = nothing, b_x = 0.5, μ_x = 0.0, σ_x2 = 1.0)
        @test val ≈ ref rtol = 1e-8
        z, x = G._mode_xs(Poisson(), y, ones_n, Λ, β, G.LogLink(), 0.5, 0.0, 1.0)
        @test vcat(z, x) ≈ û rtol = 1e-6
        # the vector path with one predictor is the same model
        valm = G.laplace_loglik_site_mi(Poisson(), y, ones_n, Λ, β, G.LogLink();
                                        x = [missing], b = [0.5], μ = [0.0], Lx = fill(1.0, 1, 1))
        @test valm ≈ ref rtol = 1e-8
    end

    @testset "two missing predictors, counts about $scale" for scale in (30, 3000)
        y = round.(Int, scale .* [1.0, 0.8, 0.9, 1.1, 0.95])
        b = [0.5, -0.3]; m = [0.2, -0.1]
        Lx = [1.0 0.0; 0.4 0.8]
        ref, _ = _f817_laplace_ref(y, β, Λ, b, m, inv(Lx * Lx'))
        val = G.laplace_loglik_site_mi(Poisson(), y, ones_n, Λ, β, G.LogLink();
                                       x = [missing, missing], b = b, μ = m, Lx = Lx)
        @test val ≈ ref rtol = 1e-8
    end
end
