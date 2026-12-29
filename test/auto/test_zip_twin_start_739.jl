# refs #739: from its own warm start `fit_zip_gllvm` could stop, with `converged = true`,
# far below a point of the same likelihood that the `zi_poisson()` twin route reaches.
using GLLVModels, Test, Random, Distributions

function _sim_zip_739(p, n, seed)
    rng = MersenneTwister(seed)
    L = [0.5 * randn(rng) + (i == 1 ? 0.5 : 0.0) for i in 1:p]
    z = randn(rng, n); x = randn(rng, n)
    b0 = 0.5 .* (rand(rng, p) .- 0.5); b = 0.4 .* randn(rng, p)
    Y = zeros(p, n)
    for t in 1:p, s in 1:n
        eta = b0[t] + L[t] * z[s] + b[t] * x[s]
        rand(rng)                                  # one draw kept to fix the stream
        Y[t, s] = rand(rng) < 0.25 ? 0.0 : rand(rng, Poisson(exp(eta + 0.8)))
    end
    return Y
end

@testset "fit_zip_gllvm is not below the zi_poisson() twin route (refs #739)" begin
    Y = _sim_zip_739(8, 100, 2)
    a = fit_zip_gllvm(Y; K = 1)
    b = fit_zi_gllvm(Y; family = GLLVModels.ZiPoisson(), K = 1)
    @test b.converged
    @test a.converged
    @test a.loglik >= b.loglik - 1e-3
    @test a.loglik ≈ GLLVModels.zip_marginal_loglik_laplace(Y, a.Λc, a.βz, a.βc)
end
