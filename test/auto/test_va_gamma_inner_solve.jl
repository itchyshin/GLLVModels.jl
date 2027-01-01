using GLLVModels, Test

# The Gamma, Exponential and delta-Gamma VA sites profile (m, log v) with L-BFGS from the
# prior (m = 0, v = 1) under a 100-iteration cap, and the result was returned without a
# look at whether the search had converged. With loadings of about 2 or more the prior is a
# poor start (the exponent -β_t + ½ Σ_k Λ_tk² is far above zero, so the ELBO there is of
# order -1e13), the search needs more than 100 iterations, and the value returned was the
# ELBO at an unconverged iterate. An unconverged search is now run once more from a second
# start and the larger value is kept.

# RNG-free data (the same numbers on every Julia version): loadings of amplitude `s`.
function _vgi_case(rep, p, K, n, s)
    Λ = [s * sin(7.0 * t + 3.0 * k + 1.3 * rep) for t in 1:p, k in 1:K]
    β = [0.5 * cos(2.0 * t + rep) for t in 1:p]
    Z = [1.2 * sin(5.0 * k + 2.0 * i + 0.7 * rep) for k in 1:K, i in 1:n]
    Y = [exp(clamp(β[t] + sum(Λ[t, k] * Z[k, i] for k in 1:K), -8, 8)) *
         (0.4 + 1.2 * abs(sin(11.0 * t + 13.0 * i + rep))) for t in 1:p, i in 1:n]
    return Y, Λ, β
end

@testset "Gamma / Exponential / delta-Gamma VA: unconverged inner solve" begin
    GM = GLLVModels
    @testset "large loadings: the iteration cap does not change the value" begin
        # On main a88b78d8f the default call differed from the long one in 10 of 12
        # (Gamma), 10 of 12 (Exponential) and 8 of 12 (delta-Gamma) of these data sets,
        # by up to 1.7e6.
        for rep in 1:12
            Y, Λ, β = _vgi_case(rep, 5, 2, 8, 6.0)
            g  = GM.gamma_marginal_loglik_va(Y, Λ, β, 3.0)
            gl = GM.gamma_marginal_loglik_va(Y, Λ, β, 3.0; maxiter = 20_000)
            @test isfinite(g)
            @test g ≈ gl rtol = 1e-7
            e  = GM.exponential_marginal_loglik_va(Y, Λ, β)
            el = GM.exponential_marginal_loglik_va(Y, Λ, β; maxiter = 20_000)
            @test isfinite(e)
            @test e ≈ el rtol = 1e-7
            Yd = copy(Y); Yd[1, :] .= 0.0; Yd[3, 2:2:end] .= 0.0
            βz = fill(0.3, 5)
            d  = GM.delta_gamma_marginal_loglik_va(Yd, Λ, βz, β, 3.0)
            dl = GM.delta_gamma_marginal_loglik_va(Yd, Λ, βz, β, 3.0; maxiter = 20_000)
            @test isfinite(d)
            @test d ≈ dl rtol = 1e-7
        end
    end

    @testset "a masked cell stays out of the second start" begin
        Y, Λ, β = _vgi_case(3, 5, 2, 8, 6.0)
        msk = trues(5, 8); msk[2, 3] = false; msk[4, 7] = false
        g = GM.gamma_marginal_loglik_va(Y, Λ, β, 3.0; mask = msk)
        Y2 = copy(Y); Y2[2, 3] = 1e9; Y2[4, 7] = 1e-9          # masked cells are not read
        @test GM.gamma_marginal_loglik_va(Y2, Λ, β, 3.0; mask = msk) == g
        @test g ≈ GM.gamma_marginal_loglik_va(Y, Λ, β, 3.0; mask = msk, maxiter = 20_000) rtol = 1e-7
        e = GM.exponential_marginal_loglik_va(Y, Λ, β; mask = msk)
        @test GM.exponential_marginal_loglik_va(Y2, Λ, β; mask = msk) == e
        @test e ≈ GM.exponential_marginal_loglik_va(Y, Λ, β; mask = msk, maxiter = 20_000) rtol = 1e-7
    end

    @testset "a converged search keeps its value" begin
        # Measured on main a88b78d8f (Julia 1.12.6): every site converges from the prior.
        Y, Λ, β = _vgi_case(1, 5, 2, 8, 1.0)
        @test GM.gamma_marginal_loglik_va(Y, Λ, β, 3.0) ≈ -46.462293123819805 rtol = 1e-10
        @test GM.exponential_marginal_loglik_va(Y, Λ, β) ≈ -56.91703837883899 rtol = 1e-10
    end

    @testset "the second start" begin
        Y, Λ, β = _vgi_case(2, 4, 2, 3, 2.0)
        ψ = GM._va_gamma_alt_start(view(Y, :, 1), Λ .^ 2, β, 3.0, nothing)
        @test length(ψ) == 4
        @test all(iszero, ψ[1:2])                 # m = 0
        @test all(x -> isfinite(x) && x <= 0, ψ[3:4])   # log v <= 0, finite
        # zero, masked and non-positive cells do not enter it
        y0 = [0.0, Y[2, 1], Y[3, 1], Y[4, 1]]
        obs = Bool[1, 1, 0, 1]
        ψm = GM._va_gamma_alt_start(y0, Λ .^ 2, β, 3.0, obs)
        yk = [0.0, Y[2, 1], 0.0, Y[4, 1]]
        @test ψm == GM._va_gamma_alt_start(yk, Λ .^ 2, β, 3.0, nothing)
        # an intercept far below zero does not overflow it
        @test all(isfinite, GM._va_gamma_alt_start([1.0, 2.0], [4.0 1.0; 1.0 9.0], [-900.0, -800.0], 3.0, nothing))
    end
end
