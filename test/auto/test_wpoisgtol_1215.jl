using GLLVModels, Test, Random, Distributions

# Q-F21-3: the outer g_tol of a weighted Poisson fit was absolute. Multiplying every weight
# by a constant c multiplies the objective and its gradient by c, so the same test accepted
# a point that is up to 1/c times too far from stationary: on this data the default fit
# reported converged = true at a gradient per unit weight of 5e-3 for c = 1e-3 and of 6 for
# c = 1e-6. The test is now made per unit of weight, trait by trait. The assertion is on the
# gradient of the objective divided by c (central finite differences of the marginal the
# fitter minimises), for every scale, large ones included.
function _wp15_relgrad(f, Y, W, c)
    p, n = size(Y); K = size(f.Λ, 2)
    Yc = Integer.(Y); N1 = ones(Int, p, n)
    nll(θ) = -GLLVModels.marginal_loglik_laplace(Poisson(), Yc, N1,
        GLLVModels.unpack_lambda(θ[(p + 1):end], p, K), θ[1:p], LogLink(); weights = W)
    θ = vcat(f.β, GLLVModels.pack_lambda(f.Λ))
    g = map(eachindex(θ)) do i
        h = 1e-6; e = zeros(length(θ)); e[i] = h
        (nll(θ + e) - nll(θ - e)) / (2h)
    end
    # c: the common weight, or one mean weight per trait (K = 1: θ = β then the loadings)
    return maximum(abs.(g) ./ (c isa Real ? c : vcat(c, c)))
end

@testset "weighted Poisson verdict does not depend on the scale of the weights" begin
    rng = MersenneTwister(7)
    p, n, K = 5, 60, 1
    z = randn(rng, n)
    lam = [0.5, -0.4, 0.3, 0.6, -0.2]
    b = [0.5, 1.0, 0.2, 0.8, 0.4]
    Y = [Float64(rand(rng, Poisson(exp(b[t] + lam[t] * z[j])))) for t in 1:p, j in 1:n]

    for c in (1.0, 1e-3, 1e-6, 1e3, 1e8)
        W = fill(c, p, n)
        f = fit_poisson_gllvm(Y; K = K, weights = W)
        # the same verdict at every scale, and a converged fit is stationary per unit weight
        @test f.converged
        @test _wp15_relgrad(f, Y, W, c) < 1e-3
    end
end

@testset "uneven weights: each trait is judged on its own weight scale" begin
    gt = GLLVModels._weighted_g_tol
    @test gt(1e-5, nothing) == 1e-5
    @test gt(1e-5, ones(2, 3)) == 1e-5
    @test gt(1e-5, fill(1e-3, 2, 3)) ≈ 1e-8
    @test gt(1e-5, fill(1e8, 2, 3)) ≈ 1e3
    @test gt(1e-5, [1e-3 0.0; 1e-3 0.0]) ≈ 1e-8          # weight 0 = unobserved, not averaged in
    # half the traits at weight 1, half at 1e6: the mean over all cells would give about 5
    @test gt(1e-5, [ones(2, 3); fill(1e6, 2, 3)]) ≈ 1e-5
    @test gt(1e-5, [1e-8 1e-8; 1.0 1.0]) ≈ 1e-13
    @test gt(1e-5, [1.0 3.0; 1.0 3.0]) ≈ 2e-5             # uneven over sites: the trait mean

    # The verdict. The objective is a quadratic with its minimum at 0 and one curvature per
    # trait, equal to that trait's weight (p = 2, K = 1: θ = β1, β2, λ1, λ2).
    met = GLLVModels._weighted_g_met
    quad(w) = θ -> 100 * sum(w) + (w[1] * (θ[1]^2 + θ[3]^2) + w[2] * (θ[2]^2 + θ[4]^2)) / 2
    for w in ([1.0, 1.0], [1.0, 1e6], [1e6, 1.0], [1e-6, 1.0]), c in (1e-6, 1.0, 1e6)
        f = quad(c .* w); W = repeat(c .* w, 1, 3)
        ok(θ) = met(f, θ, f(θ), 1e-5, W, 1)              # limit per unit weight: 2e-3
        @test ok([1e-3, 1e-3, 1e-3, 1e-3])
        for i in 1:4                                      # off in one entry, light trait or heavy
            @test !ok([k == i ? 0.1 : 0.0 for k in 1:4])
        end
    end

    # Whole fits: one light trait, and weights uneven over sites.
    rng = MersenneTwister(7)
    p, n = 5, 60
    z = randn(rng, n)
    lam = [0.5, -0.4, 0.3, 0.6, -0.2]
    b = [0.5, 1.0, 0.2, 0.8, 0.4]
    Y = [Float64(rand(rng, Poisson(exp(b[t] + lam[t] * z[j])))) for t in 1:p, j in 1:n]
    bytrait(v) = repeat(v, 1, n)
    for W in (bytrait([1e-3, 1.0, 1.0, 1.0, 1.0]), repeat(exp10.(range(-3, 3; length = n))', p, 1))
        f = fit_poisson_gllvm(Y; K = 1, weights = W)
        @test f.converged
        @test _wp15_relgrad(f, Y, W, vec(sum(W; dims = 2)) ./ n) < 1e-3
    end
    # One trait at 1e-8: the fit stops where the objective no longer resolves that trait, at a
    # gradient of 19 per unit of its weight. It used to report converged = true.
    @test !fit_poisson_gllvm(Y; K = 1, weights = bytrait([1e-8, 1.0, 1.0, 1.0, 1.0])).converged
end
