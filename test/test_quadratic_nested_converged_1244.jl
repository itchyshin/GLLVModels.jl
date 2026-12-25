# #1244 A: veto converged when quadratic Laplace loglik ends below the nested linear fit.
using GLLVModels, Test, Random, Distributions

@testset "#1244 quadratic converged veto below nested linear" begin
    @testset "veto helper (synthetic likelihoods)" begin
        @test GLLVModels._quadratic_veto_converged_below_nested(-100.0, -50.0, true) == false
        @test GLLVModels._quadratic_veto_converged_below_nested(-50.0, -100.0, true) == true
        @test GLLVModels._quadratic_veto_converged_below_nested(-50.0, -100.0, false) == false
        @test GLLVModels._quadratic_veto_converged_below_nested(-50.0, NaN, true) == true
    end

    @testset "synthetic Poisson quadratic data: at or above nested linear" begin
        Random.seed!(1244)
        p, K, n = 6, 1, 50
        β = log.(fill(4.0, p))
        Λ = reshape(0.4 .* randn(p), p, K)
        D = reshape(-0.12 .* (0.5 .+ rand(p)), p, K)
        Z = randn(n, K)
        Y = Matrix{Int}(undef, p, n)
        for s in 1:n, t in 1:p
            η = β[t] + Λ[t, 1] * Z[s, 1] + D[t, 1] * Z[s, 1]^2
            Y[t, s] = rand(Poisson(exp(η)))
        end
        lin = fit_poisson_gllvm(Y; K = K, iterations = 200)
        quad = fit_quadratic_gllvm(Y; family = Poisson(), K = K, iterations = 200)
        @test isfinite(quad.loglik)
        @test quad.loglik >= lin.loglik - 1e-6 || !quad.converged
    end
end