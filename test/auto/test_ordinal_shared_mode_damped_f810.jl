# Shared-cutpoint ordinal Laplace mode: the undamped Newton loop overshot at moderate
# loadings and returned a point that is not a mode (the #574 defect, fixed there for the
# per-trait search only). The returned z must be a stationary point of the penalised
# site log-posterior q(z) = Σ log P(y_t | z) − ‖z‖²/2.
using Test, GLLVModels, Random, LinearAlgebra
const _GO810 = GLLVModels

function _f810_grad(y, Λ, τ, z, link)
    η = _GO810._clamp_eta.(Λ * z)
    s = [_GO810._ord_score_weight(Int(y[t]), η[t], τ, link)[1] for t in eachindex(y)]
    return Λ' * s .- z
end
_f810_q(y, Λ, τ, z, link) =
    sum(_GO810._ord_logprob(Int(y[t]), _GO810._clamp_eta(dot(view(Λ, t, :), z)), τ, link)
        for t in eachindex(y)) - 0.5 * dot(z, z)

@testset "shared-cutpoint ordinal mode search is damped (f8-10-1214)" begin
    link = _GO810.LogitLink()
    @testset "random sites, loading scale $scale" for scale in (1.0, 3.0, 6.0)
        Random.seed!(11)
        nbad = 0
        for _ in 1:400
            p = rand(3:8); K = rand(1:2); C = rand(3:6)
            Λ = scale .* randn(p, K)
            τ = sort(randn(C - 1)) .* 1.5
            y = rand(1:C, p)
            z = _GO810._ordinal_laplace_mode(y, Λ, τ, link)
            # stationary, or pinned where the ±30 η-clamp makes q flat in a direction
            g = _f810_grad(y, Λ, τ, z, link)
            clamped = any(>=(30.0 - 1e-9), abs.(Λ * z))
            (maximum(abs, g) < 1e-6 || clamped) || (nbad += 1)
            # never worse than the start z = 0
            @test _f810_q(y, Λ, τ, z, link) >= _f810_q(y, Λ, τ, zeros(K), link) - 1e-9
        end
        @test nbad == 0
    end

    @testset "marginal agrees with quadrature where the old loop failed" begin
        # one K = 1 site found by the scan above: exact marginal by trapezoid quadrature
        Random.seed!(11)
        hit = nothing
        for _ in 1:400
            p = rand(3:8); K = rand(1:2); C = rand(3:6)
            Λ = 3.0 .* randn(p, K); τ = sort(randn(C - 1)) .* 1.5; y = rand(1:C, p)
            K == 1 || continue
            zs = range(-12, 12; length = 48001)
            f(z) = exp(_f810_q(y, Λ, τ, [z], link)) / sqrt(2π)
            exact = log(step(zs) * sum(f, zs))
            lap = _GO810.ordinal_loglik_site(y, Λ, τ, link)
            # a Laplace value at the true mode is within a few tenths of the exact
            # marginal on these sites; the non-stationary centre was off by far more
            @test abs(lap - exact) < 1.0
        end
    end

    @testset "well-conditioned sites keep their value" begin
        Random.seed!(5)
        Y = rand(1:3, 4, 30); Λ = reshape([0.5, 0.4, -0.3, 0.6], 4, 1); τ = [-0.5, 0.7]
        @test _GO810.ordinal_marginal_loglik_laplace(Y, Λ, τ) ≈ -133.72011861740438 rtol = 1e-12
    end

    # At z = 0 the observed category has probability 3e-15. The log-scale kernel
    # keeps a finite tail contribution there (the old 1e-12 floor made the first
    # steps look like a loss). A strong X_lv effect reaches this through `offset`.
    # The search must not stop there.
    @testset "a start below the probability floor still reaches the mode" begin
        l = _GO810.ProbitLink(); Λ = fill(2.0, 1, 1); τ = [-0.5, 0.5]; y = [3]; o = [-7.3]
        q(z) = _GO810._ord_logprob(3, 2z + o[1], τ, l) - z^2 / 2
        zs = range(-12, 12; length = 48001)
        z = _GO810._ordinal_laplace_mode(y, Λ, τ, l; offset = o)
        @test z[1] ≈ zs[argmax(q.(zs))] atol = 1e-3
        exact = log(step(zs) * sum(exp ∘ q, zs) / sqrt(2π))
        @test abs(_GO810.ordinal_loglik_site(y, Λ, τ, l; offset = o) - exact) < 0.1
    end
end
