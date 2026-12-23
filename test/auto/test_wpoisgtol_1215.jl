using GLLVModels, Test, Random, Distributions

# Q-F21-3: the outer g_tol of a weighted Poisson fit was absolute. Multiplying every weight
# by a constant c multiplies the objective and its gradient by c, so the same test accepted
# a point that is up to 1/c times too far from stationary: on this data the default fit
# reported converged = true at a gradient per unit weight of 5e-3 for c = 1e-3 and of 6 for
# c = 1e-6. The tolerance now follows the mean positive weight. The assertion is on the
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
    return maximum(abs, g) / c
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
