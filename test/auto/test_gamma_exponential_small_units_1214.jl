# Gamma and Exponential Laplace fits must not depend on the unit of the response beyond the
# Jacobian: y -> c*y shifts every intercept by log(c) and the log-likelihood by -N*log(c).
# The warm start floored y at an absolute 1e-6, so responses all below it gave a constant
# start, Λ = 0 (a stationary point), and the K = 0 solution came back with converged = true.
using Test, Random, Distributions, GLLVModels

@testset "Gamma and Exponential fits: responses in small units (below 1e-6)" begin
    rng = MersenneTwister(3)
    p, n = 5, 80
    Yg = [rand(rng, Gamma(2.0, exp(1 + 0.3 * sin(t + i)) / 2)) for t in 1:p, i in 1:n]
    base = fit_gamma_gllvm(Yg; K = 1)
    nrm(A) = sqrt(sum(abs2, A))
    @test nrm(base.Λ) > 0.3
    @testset "Gamma, every trait scaled by $c" for c in (1e-9, 1e-10)
        r = fit_gamma_gllvm(Yg .* c; K = 1)
        @test r.converged
        @test r.loglik + p * n * log(c) ≈ base.loglik atol = 1e-6
        @test nrm(r.Λ) ≈ nrm(base.Λ) rtol = 1e-5
        @test r.β .- log(c) ≈ base.β atol = 1e-5
        @test r.α ≈ base.α rtol = 1e-6
    end
    @testset "Gamma, one trait in small units" begin
        d = [1e-9, 1.0, 1.0, 1.0, 1.0]
        r = fit_gamma_gllvm(Yg .* d; K = 1)
        @test r.converged
        @test r.loglik + n * log(1e-9) ≈ base.loglik atol = 1e-6
        @test r.β .- log.(d) ≈ base.β atol = 1e-5
    end
    @testset "Gamma, small units with masked cells" begin
        msk = trues(p, n); msk[1, 3] = false; msk[4, 10:12] .= false
        bm = fit_gamma_gllvm(Yg; K = 1, mask = msk)
        r = fit_gamma_gllvm(Yg .* 1e-9; K = 1, mask = msk)
        @test r.converged
        @test r.loglik + count(msk) * log(1e-9) ≈ bm.loglik atol = 1e-6
        @test nrm(r.Λ) ≈ nrm(bm.Λ) rtol = 1e-5
    end
    @testset "Exponential, every trait scaled by 1e-9" begin
        rng2 = MersenneTwister(11)
        pe, ne = 6, 150
        z = randn(rng2, ne)
        lam = [1.0, -1.0, 0.8, -0.8, 1.2, 0.9]
        Ye = [rand(rng2, Exponential(exp(0.5 + lam[t] * z[i]))) for t in 1:pe, i in 1:ne]
        be = fit_exponential_gllvm(Ye; K = 1)
        @test nrm(be.Λ) > 1.0
        r = fit_exponential_gllvm(Ye .* 1e-9; K = 1)
        @test r.converged
        @test r.loglik + pe * ne * log(1e-9) ≈ be.loglik atol = 1e-6
        @test nrm(r.Λ) ≈ nrm(be.Λ) rtol = 1e-5
        @test r.β .- log(1e-9) ≈ be.β atol = 1e-5
    end
    @testset "ordinary units are unchanged by the relative floor" begin
        # responses with a mean above 1 keep the 1e-6 floor exactly
        r1 = fit_gamma_gllvm(Yg; K = 1)
        @test r1.loglik == base.loglik
        @test r1.Λ == base.Λ
    end
end
