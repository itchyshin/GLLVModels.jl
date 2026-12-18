using GLLVModels, Test, Random, LinearAlgebra, Distributions, Optim

# #1632: the Gaussian profile path (src/fit.jl) took `converged` from Optim.converged(res),
# which is also true for an x-only stop. A covariate column multiplied by 1e4 or 1e6 made
# the first steps tiny in x, so the run stopped on `x_tol` after two iterations with the
# gradient about 1e5 times `g_tol`, a log-likelihood short of the optimum, and
# converged = true. The fit must continue on the gradient test (as the masked route does,
# #735) and report converged only when the final gradient meets `g_tol`. The fit is
# equivariant to the column scale, so the scaled fits are compared with the unscaled one.
@testset "Gaussian covariate fit: an x-only stop is not converged (#1632)" begin
    Random.seed!(12)
    p, n = 3, 24
    temp = randn(n)
    Y = randn(p, n) .+ 0.3 .* reshape(temp, 1, n)
    g_tol = 1e-6
    fit1 = gllvm(@formula(y ~ 1 + temp), Y, (temp = temp,); family = Normal(), K = 1)
    @test fit1.converged
    @test Optim.g_residual(fit1.optim_result) <= g_tol
    for sc in (1e4, 1e6)
        f = gllvm(@formula(y ~ 1 + temp), Y, (temp = temp .* sc,); family = Normal(), K = 1)
        @test f.converged
        @test Optim.g_residual(f.optim_result) <= g_tol
        @test isapprox(f.logLik, fit1.logLik; atol = 1e-8)
        # β = (p intercepts, common slope); the slope scales as 1/sc
        @test isapprox(f.pars.β[1:p], fit1.pars.β[1:p]; atol = 1e-5)
        @test isapprox(f.pars.β[p + 1] * sc, fit1.pars.β[p + 1]; atol = 1e-5)
    end
    # converged never outruns the gradient test: with the polish budget exhausted the
    # verdict is false, not a copied x/f flag.
    f0 = gllvm(@formula(y ~ 1 + temp), Y, (temp = temp .* 1e6,); family = Normal(), K = 1,
               iterations = 1)
    @test f0.converged == (Optim.g_residual(f0.optim_result) <= g_tol)
end
