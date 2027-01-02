module TestW25AAghqGridParity

using Test
using Random
using LinearAlgebra
using Distributions: Poisson, Binomial
import ForwardDiff
import GLLVModels as G

@testset "Wave 25A AGHQ grid and adaptation" begin
    rng = Random.Xoshiro(2501)
    @testset "R expand.grid order and normal correction" begin
        g = G.aghq_grid(Int8(2), Int8(2))
        @test g.nodes ≈ [-1.0 -1; 1 -1; -1 1; 1 1]
        @test g.logw ≈ fill(log(2π) + 1 - log(4), 4)
        @test G.aghq_grid_ok(g)
        @test G.aghq_grid_ok(G.aghq_grid(6, 1))
        @test G.aghq_grid_ok(G.aghq_grid(Int8(4), Int8(5)))
        for bad in (0, -1, true, 1.5, Inf, NaN, missing, big(typemax(Int)) + 1)
            @test_throws ArgumentError G.aghq_grid(bad, 2)
            @test_throws ArgumentError G.aghq_grid(2, bad)
        end
        @test_throws ArgumentError G.aghq_grid(64, 2)
        @test_throws ArgumentError G.aghq_grid(1, typemax(Int))
        for tol in (-1, Inf, -Inf, NaN, missing)
            @test_throws ArgumentError G.aghq_grid_ok(g; tol)
        end
        g.logw .+= 1e-5
        @test !G.aghq_grid_ok(g)
        @test !G.aghq_grid_ok(g; tol = 1e-4) # second moment still fails
        point = G.aghq_grid(1, 1)
        point.logw[1] += 1e-5
        @test !G.aghq_grid_ok(point)
        @test G.aghq_grid_ok(point; tol = 1e-4)
    end

    @testset "R symmetrization and conditional curvature repair" begin
        m = randn(rng, 2)
        H = [2.0 0.4; 0.2 1.0]
        a = G.aghq_adaptation(m, H)
        @test !a.curvature_repaired
        @test a.inverse_root * a.inverse_root' ≈ inv((H + H') / 2)
        @test a.logjac ≈ -logdet((H + H') / 2) / 2
        m[1] = NaN
        @test all(isfinite, a.mode)
        for h in (-1.0, 0.0, 1e-12)
            b = G.aghq_adaptation([0.0], fill(h, 1, 1))
            @test b.curvature_repaired == (h ≤ 0)
            @test b.minimum_eigenvalue ≈ h
            @test b.inverse_root[1] ≈ inv(sqrt(h ≤ 0 ? 1e-8 : h))
        end
        @test_throws ArgumentError G.aghq_adaptation([], zeros(0, 0))
        @test_throws ArgumentError G.aghq_adaptation(0, ones(1, 1))
        @test_throws ArgumentError G.aghq_adaptation([0], [1])
        @test_throws ArgumentError G.aghq_adaptation([0], ones(1, 2))
        @test_throws DimensionMismatch G.aghq_adaptation([0], ones(2, 2))
        for x in (NaN, Inf, missing, 1im, big"1e500")
            @test_throws ArgumentError G.aghq_adaptation([x], ones(1, 1))
            @test_throws ArgumentError G.aghq_adaptation([0], fill(x, 1, 1))
        end
    end

    @testset "frozen integral and malformed buffers" begin
        a = G.aghq_adaptation([0.0], ones(1, 1))
        g = G.aghq_grid(1, 3)
        normal(z) = -(sum(abs2, z) + log(2π)) / 2
        integral(x) = G.aghq_frozen_logintegral(z -> x + normal(z), a, g)
        @test integral(0.0) ≈ 0 atol = 1e-12
        @test ForwardDiff.derivative(integral, 0.3) ≈ 1
        @test G.aghq_frozen_logintegral(z -> -Inf, a, g) == -Inf
        # nonfinite values are passed on to the optimiser, not thrown
        @test isnan(G.aghq_frozen_logintegral(z -> NaN, a, g))
        for bad in (G.AGHQGrid(zeros(0, 1), Float64[], 1, 1),
                    G.AGHQGrid(zeros(1, 0), [0.0], 0, 1),
                    G.AGHQGrid(zeros(1, 1), [0.0], 1, 0),
                    G.AGHQGrid(zeros(1, 1), [0.0], 1, 2),
                    G.AGHQGrid(zeros(1, 2), [0.0], 1, 1),
                    G.AGHQGrid(zeros(1, 1), Float64[], 1, 1),
                    G.AGHQGrid(ones(1, 1), [0.0], 1, 1),
                    G.AGHQGrid(fill(NaN, 2, 1), zeros(2), 1, 2),
                    G.AGHQGrid(zeros(1, 1), [-Inf], 1, 1))
            @test !G.aghq_grid_ok(bad)
            @test_throws ArgumentError G.aghq_frozen_logintegral(normal, a, bad)
        end
        @test_throws DimensionMismatch G.aghq_frozen_logintegral(normal, a, G.aghq_grid(2, 1))
        for bad in (G.AGHQAdaptation([0.0], ones(1, 2), 0.0, false, 1.0),
                    G.AGHQAdaptation([NaN], ones(1, 1), 0.0, false, 1.0),
                    G.AGHQAdaptation([0.0], fill(Inf, 1, 1), 0.0, false, 1.0),
                    G.AGHQAdaptation([0.0], ones(1, 1), Inf, false, 1.0),
                    G.AGHQAdaptation([0.0], ones(1, 1), 0.0, false, NaN))
            @test_throws ArgumentError G.aghq_frozen_logintegral(normal, bad, g)
        end
    end

    @testset "site and marginal layout, controls, and observed cells" begin
        Λ = 0.2 .* randn(rng, 2, 1)
        β = [0.2, -0.1]
        Y = [1.0 0 2; 2 1 0]
        N = ones(2, 3)
        y, n = Y[:, 1], N[:, 1]
        site(y, n, L, b; kw...) =
            G.aghq_stage1a_loglik_site(Poisson(), y, n, L, b, G.LogLink(); kw...)
        marginal(Y, N, L, b; kw...) =
            G.aghq_stage1a_marginal_loglik(Poisson(), Y, N, L, b, G.LogLink(); kw...)
        off = 0.1 .* randn(rng, 2, 3)
        mask = Bool[1 0 1; 0 1 1]
        for k in (1, 3)
            expected = sum(site(Y[:, i], N[:, i], Λ, β; k, offset = off[:, i],
                                mask = mask[:, i]) for i in axes(Y, 2))
            @test isfinite(expected)
            @test marginal(Y, N, Λ, β; k, mask, offset = off) ≈ expected
            masked = site([1.0, missing], [1.0, NaN], Λ, β; k,
                          mask = [true, false], offset = [0.0, Inf])
            @test masked ≈ site([1.0], [1.0], Λ[1:1, :], β[1:1]; k)
        end
        for kw in ((; k = 0), (; k = true), (; k = 1.2), (; maxiter = 0),
                   (; tol = NaN), (; tol = Inf), (; tol = -1))
            @test_throws ArgumentError site(y, n, Λ, β; kw...)
            @test_throws ArgumentError marginal(Y, N, Λ, β; kw...)
        end
        for (yy, nn, L, b) in ((y[1:1], n, Λ, β), (y, n[1:1], Λ, β),
                (y, n, Λ[1:1, :], β), (y, n, zeros(2, 0), β), (y, n, Λ, β[1:1]),
                ([1, missing], n, Λ, β),
                (y, n, fill(NaN, 2, 1), β), (y, n, Λ, [0, Inf]))
            @test_throws ArgumentError site(yy, nn, L, b)
        end
        @test_throws ArgumentError site([1.5, 0], n, Λ, β)
        @test_throws ArgumentError site([-1, 0], n, Λ, β)
        for trials in ([1, 1], [1, 2.5], [-1, 2])
            @test_throws ArgumentError G.aghq_stage1a_loglik_site(
                Binomial(), y, trials, Λ, β, G.LogitLink())
        end
        @test isfinite(G.aghq_stage1a_loglik_site(
            Binomial(), y, [2, 3], Λ, β, G.LogitLink()))
        for kw in ((; mask = [true]), (; mask = [0, 1]), (; offset = [0.0]),
                   (; offset = zeros(2, 1)), (; offset = [NaN, 0]))
            @test_throws ArgumentError site(y, n, Λ, β; kw...)
        end
        for kw in ((; mask = trues(2, 2)), (; mask = ones(2, 3)),
                   (; offset = zeros(3, 2)), (; offset = [0.0 0 Inf; 0 0 0]))
            @test_throws ArgumentError marginal(Y, N, Λ, β; kw...)
        end
        @test_throws ArgumentError marginal(Y, N[:, 1:2], Λ, β)
        @test_throws ArgumentError marginal(Y, N, Λ, [0.0])
        # correct calls that stay accepted
        # zero exposure with a zero count contributes nothing, like a masked cell
        for k in (1, 15)
            zero_exposure = site([1, 0], n, Λ, β; k, offset = [0.1, -Inf])
            @test zero_exposure ≈ site([1, 0], n, Λ, β; k, offset = [0.1, 0.0],
                                       mask = [true, false])
        end
        @test_throws ArgumentError site([1, 2], n, Λ, β; offset = [0.1, -Inf])
        @test site([0, 0], n, Λ, β; offset = -Inf) ≈ 0 atol = 1e-8
        @test_throws ArgumentError site([1, 0], n, Λ, β; offset = -Inf)
        @test marginal(zeros(2, 0), zeros(2, 0), Λ, β) == 0.0
        @test site(y, n, Λ, β; offset = 0.1) ≈ site(y, n, Λ, β; offset = [0.1, 0.1])
        @test site(y, [NaN, NaN], Λ, β) ≈ site(y, n, Λ, β)
        @test site(y, n, Λ, β; tol = 0) ≈ site(y, n, Λ, β)
        Y[end] = NaN
        @test_throws ArgumentError marginal(Y, N, Λ, β)
    end
end

@testset "many nodes: underflowed outer weights are accepted (2207)" begin
    for k in (61, 101)
        g = G.aghq_grid(1, k)
        @test size(g.nodes) == (k, 1)
        @test G.aghq_grid_ok(g; tol = 1e-6)
        a = G.aghq_adaptation([0.0], ones(1, 1))
        normal(z) = -(sum(abs2, z) + log(2π)) / 2
        @test G.aghq_frozen_logintegral(normal, a, g) ≈ 0 atol = 1e-8
    end
end

end # module
