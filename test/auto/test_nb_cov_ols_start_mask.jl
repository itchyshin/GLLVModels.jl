using GLLVModels, Test, Random
import Distributions
const GMO = GLLVModels

# The second start of `fit_nb_gllvm_grouped_cov` (`starts = :both`, the default) is a pooled
# least-squares fit of the covariates. It summed over every cell, so it read `X` at the cells
# the mask marks unobserved. Covariates may be NaN there (the fitter's own covariate check
# allows it, and the sibling Gamma, Beta and NB1 covariate fitters accept such an `X`): γ
# then came out NaN and the fit stopped with "invalid argument #4 to LAPACK call". Finite
# values at those cells shifted the start instead.
@testset "NB2 grouped-cov: the least-squares start reads observed cells only" begin
    @testset "_cov_ols_start with a mask" begin
        rng = MersenneTwister(1)
        p, n = 5, 30
        X = randn(rng, p, n, 2)
        β = randn(rng, p); γ = [0.7, -0.4]
        Z = [β[t] + γ[1] * X[t, i, 1] + γ[2] * X[t, i, 2] for t in 1:p, i in 1:n]
        msk = trues(p, n)
        for (t, i) in ((1, 3), (2, 7), (2, 8), (4, 30), (5, 1))
            msk[t, i] = false
        end
        Zm = copy(Z); Zm[.!msk] .= 123.0          # placeholder responses
        Xnan = copy(X); Xnan[.!msk, :] .= NaN
        Xbig = copy(X); Xbig[.!msk, :] .= 1e3
        for Xm in (Xnan, Xbig)
            β̂, γ̂, R = GMO._cov_ols_start(Zm, Xm; mask = msk)
            @test γ̂ ≈ γ atol = 1e-6
            @test β̂ ≈ β atol = 1e-6
            @test all(isfinite, R)
            @test maximum(abs, R) < 1e-6
        end
        # no mask: the historical start, bit for bit
        b0, g0, R0 = GMO._cov_ols_start(Z, X)
        b1, g1, R1 = GMO._cov_ols_start(Z, X; mask = nothing)
        @test b0 == b1 && g0 == g1 && R0 == R1
        @test g0 ≈ γ atol = 1e-6
    end

    @testset "fit does not depend on X at unobserved cells" begin
        rng = MersenneTwister(2)
        p, n, K = 5, 60, 1
        Λ = 0.4 .* randn(rng, p, K)
        X = randn(rng, p, n, 1)
        η = 1.0 .+ Λ * randn(rng, K, n) .+ 0.5 .* X[:, :, 1]
        Y = [rand(rng, Distributions.Poisson(exp(η[t, i]) * rand(rng, Distributions.Gamma(3.0, 1 / 3.0))))
             for t in 1:p, i in 1:n]
        msk = trues(p, n)
        for _ in 1:12
            msk[rand(rng, 1:p), rand(rng, 1:n)] = false
        end
        X0 = copy(X); X0[.!msk, 1] .= 0.0
        Xbig = copy(X); Xbig[.!msk, 1] .= 1e3
        Xnan = copy(X); Xnan[.!msk, 1] .= NaN
        f0 = fit_nb_gllvm_grouped_cov(Y; X = X0, K = K, mask = msk)
        @test isfinite(f0.loglik)
        for Xm in (X, Xbig, Xnan)
            f = fit_nb_gllvm_grouped_cov(Y; X = Xm, K = K, mask = msk)   # NaN: LAPACK error on main
            @test f.loglik ≈ f0.loglik rtol = 1e-10
            @test f.γ ≈ f0.γ rtol = 1e-8
            @test f.r_group ≈ f0.r_group rtol = 1e-8
            @test f.converged == f0.converged
        end
        # the single-start fit never read those cells
        fd = fit_nb_gllvm_grouped_cov(Y; X = Xnan, K = K, mask = msk, starts = :default)
        @test isfinite(fd.loglik)
    end
end
