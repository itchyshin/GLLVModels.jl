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

    # The reference fit must run for every family. It once passed a Poisson-only keyword to
    # all of them, threw, and the check was then skipped without a message.
    lg(x) = 1 / (1 + exp(-x))
    function cell(family, n, p, K, seed, curvature)
        rng = MersenneTwister(1000 * seed + 10 * p + n)
        β = rand(rng, p) .* 0.8 .+ 0.3
        Λ = 0.5 .* randn(rng, p, 2)
        z = randn(rng, n, 2)
        n == 400 || (Λ = Λ[:, 1:K]; z = z[:, 1:K])
        η = β .+ Λ * z' .+ curvature .* sum(abs2, z; dims = 2)'
        draw(x) = family isa Poisson ? rand(rng, Poisson(exp(x))) :
                  family isa NegativeBinomial ? rand(rng, NegativeBinomial(3, 3 / (3 + exp(x)))) :
                  family isa Gamma ? rand(rng, Gamma(3, exp(x) / 3)) :
                  family isa Beta ? clamp(rand(rng, Beta(8lg(x - 0.7), 8(1 - lg(x - 0.7)))), 1e-4, 1 - 1e-4) :
                  rand(rng, Binomial(8, lg(x - 0.7)))
        return Float64.(draw.(η))
    end
    # Each cell stopped below its linear fit and said converged = true.
    cells = (
        ("Poisson", Poisson(), (80, 6, 2, 3, -0.15), (Y, N, K) -> fit_poisson_gllvm(Y; K = K)),
        ("NB2", NegativeBinomial(), (400, 5, 1, 2, 0.0), (Y, N, K) -> fit_nb_gllvm(Int.(Y); K = K)),
        ("Gamma", Gamma(), (30, 8, 1, 1, -0.15), (Y, N, K) -> fit_gamma_gllvm(Y; K = K)),
        ("Beta", Beta(), (80, 6, 2, 1, 0.0), (Y, N, K) -> fit_beta_gllvm(Y; K = K)),
        ("Binomial", Binomial(), (80, 6, 2, 1, 0.0), (Y, N, K) -> fit_binomial_gllvm(Int.(Y); K = K, N = N)),
    )
    @testset "$name: the check runs, against the nested model" for (name, family, c, linear) in cells
        Y = cell(family, c...)
        K = c[3]
        N = family isa Binomial ? fill(8, size(Y)) : nothing
        lin = linear(Y, N, K)
        @test lin.converged
        nested = GLLVModels._quadratic_nested_linear_loglik(Y, family, K,
            GLLVModels._cov_default_link(family), N; g_tol = 1e-5, iterations = 500,
            newton_maxiter = 100, newton_tol = 1e-9)
        @test nested ≈ lin.loglik atol = 1e-6
        quad = N === nothing ? fit_quadratic_gllvm(Y; family = family, K = K) :
               fit_quadratic_gllvm(Y; family = family, K = K, N = N)
        @test quad.loglik >= lin.loglik || !quad.converged
    end

    # Two-valued data where two responses are the same 0/1 column, so the linear fit warns
    # about runaway loadings. Its advice is about estimates that the caller never sees.
    @testset "warnings of the linear reference fit are not shown" begin
        rng = MersenneTwister(3)
        n, p = 40, 4
        z = randn(rng, n)
        Y = [t >= p - 1 ? Int(z[s] > 0) : Int(rand(rng) < lg(0.2 + 0.8 * z[s])) for t in 1:p, s in 1:n]
        @test_logs (:warn,) match_mode = :any fit_binomial_gllvm(Y; K = 1)
        @test_logs min_level = Base.CoreLogging.Warn fit_quadratic_gllvm(Y; family = Binomial(), K = 1)
    end
end
