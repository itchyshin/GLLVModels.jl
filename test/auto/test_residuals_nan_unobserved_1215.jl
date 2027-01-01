using GLLVModels, Test, Random, Distributions

# `residuals` on Poisson and Binomial Laplace fits (the binomial VA fit is a Laplace-path
# `BinomialFit` too) returns NaN at every unobserved cell, as R returns NA: cells the mask
# marks false, `missing` cells of Y and, for a weighted Poisson fit, zero-weight cells.
# Before, a masked cell with a finite mean got a finite residual that moved with the
# placeholder stored in Y (refs #1151).
@testset "residuals: NaN at unobserved cells, Laplace Poisson and Binomial (Q-F21-4)" begin
    G = GLLVModels
    Random.seed!(1215)
    p, n = 4, 40
    z = randn(n); lam = [0.7, -0.5, 0.4, 0.3]
    eta = 0.3 .+ lam * z'
    M = trues(p, n); M[[3, 10, 27, 44, 61, 78, 95, 112, 133, 150]] .= false

    # The residual as it was before this change: one uniform drawn per cell, a finite value at
    # every cell with a finite mean.
    function old_resid(d_of, mu, Y, rng)
        R = Matrix{Float64}(undef, size(Y)...)
        for s in axes(Y, 2), t in axes(Y, 1)
            R[t, s] = G._ds_z_discrete(d_of(t, s, mu[t, s]), Y[t, s], rand(rng))
        end
        return R
    end

    function check(fit, Y, M, d_of, pearson_of; kw = (;))
        mu = G.predict(fit, Y; mask = M, kw...)
        old = old_resid(d_of, mu, Y, MersenneTwister(7))
        @test all(isfinite, old[.!M])                    # the old behaviour: finite at masked cells
        for pl in (0, 1, 10^6)
            Yp = Float64.(Y); Yp[.!M] .= pl
            R = G.residuals(fit, Yp; mask = M, rng = MersenneTwister(7), kw...)
            @test all(isnan, R[.!M])
            @test all(isfinite, R[M])
            @test R[M] == old[M]                         # observed cells: same stream, same values
            P = G.residuals(fit, Yp; mask = M, type = :pearson, kw...)
            @test all(isnan, P[.!M])
            @test P[M] ≈ [pearson_of(mu[t, s], Y[t, s], t, s) for t in 1:p, s in 1:n][M]
        end
        # no mask: the output is unchanged and fully finite
        R0 = G.residuals(fit, Y; rng = MersenneTwister(7), kw...)
        mu0 = G.predict(fit, Y; kw...)
        @test R0 == old_resid(d_of, mu0, Y, MersenneTwister(7))
    end

    @testset "Poisson Laplace" begin
        Y = [rand(Poisson(exp(eta[t, s]))) for t in 1:p, s in 1:n]
        fit = fit_gllvm(Y; family = Poisson(), K = 1, mask = M)
        check(fit, Y, M, (t, s, m) -> Poisson(m), (m, y, t, s) -> (y - m) / sqrt(m))
        # `missing` cells of Y instead of a mask
        Ym = Matrix{Union{Missing, Int}}(Y); Ym[.!M] .= missing
        Rm = G.residuals(fit, Ym; rng = MersenneTwister(7))
        Rk = G.residuals(fit, Y; mask = M, rng = MersenneTwister(7))
        @test all(isnan, Rm[.!M]) && all(isfinite, Rm[M])
        @test Rm[M] == Rk[M]
        @test all(isnan, G.residuals(fit, Ym; type = :pearson)[.!M])
    end

    @testset "Poisson Laplace, weighted fit: zero-weight cells" begin
        Y = [rand(Poisson(exp(eta[t, s]))) for t in 1:p, s in 1:n]
        W = ones(p, n); W[2, 5] = 0.0; W[4, 30] = 0.0
        fit = fit_gllvm(Y; family = Poisson(), K = 1, weights = W)
        R = G.residuals(fit, Y; rng = MersenneTwister(7))
        @test isnan(R[2, 5]) && isnan(R[4, 30])
        @test count(isnan, R) == 2
        P = G.residuals(fit, Y; type = :pearson)
        @test isnan(P[2, 5]) && isnan(P[4, 30]) && count(isnan, P) == 2
    end

    @testset "a sum over residuals has to skip NaN" begin
        Y = [rand(Poisson(exp(eta[t, s]))) for t in 1:p, s in 1:n]
        fit = fit_gllvm(Y; family = Poisson(), K = 1, mask = M)
        P = G.residuals(fit, Y; mask = M, type = :pearson)
        mu = G.predict(fit, Y; mask = M)
        @test isnan(sum(abs2, P))
        @test sum(abs2, filter(!isnan, P)) ≈ sum(abs2, ((Y .- mu) ./ sqrt.(mu))[M])
    end

    N = fill(6, p, n)
    Yb = [rand(Binomial(6, 1 / (1 + exp(-eta[t, s])))) for t in 1:p, s in 1:n]
    bin_d = (t, s, m) -> Binomial(6, m)
    bin_p = (m, y, t, s) -> (y - 6m) / sqrt(6m * (1 - m))

    @testset "Binomial Laplace" begin
        fit = fit_gllvm(Yb; family = Binomial(), K = 1, N = N, mask = M)
        @test !G._is_binomial_aghq(fit)
        check(fit, Yb, M, bin_d, bin_p; kw = (; N = N))
        Ym = Matrix{Union{Missing, Int}}(Yb); Ym[.!M] .= missing
        Rm = G.residuals(fit, Ym; N = N, rng = MersenneTwister(7))
        Rk = G.residuals(fit, Yb; N = N, mask = M, rng = MersenneTwister(7))
        @test all(isnan, Rm[.!M]) && all(isfinite, Rm[M])
        @test Rm[M] == Rk[M]
    end

    @testset "Binomial VA" begin
        fit = fit_binomial_gllvm_va(Yb; N = N, K = 1, mask = M)
        @test !G._is_binomial_aghq(fit)
        check(fit, Yb, M, bin_d, bin_p; kw = (; N = N))
    end
end
