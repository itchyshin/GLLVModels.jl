using GLLVModels, Test, Random, Distributions

# Dunn-Smyth residuals on a masked Laplace fit whose offset is not finite at the unobserved
# cells. `fit_gllvm` accepts that offset (the engine never reads those cells) and `predict`
# returns NaN there, but `residuals(fit, Y; mask = M)` built `Poisson(NaN)` /
# `Binomial(N, NaN)` at those cells and threw a raw DomainError.
@testset "residuals: masked cells with a non-finite offset (f8-22)" begin
    G = GLLVModels
    Random.seed!(2215)
    p, n = 4, 40
    z = randn(n); lam = [0.7, -0.5, 0.4, 0.3]
    O = 0.4 .* randn(p, n)
    M = trues(p, n); M[[3, 10, 27, 44, 61, 78, 95, 112, 133, 150]] .= false
    On = copy(O); On[.!M] .= NaN            # offset unknown where the response is unobserved
    Oz = copy(O); Oz[.!M] .= 0.0            # the same fit, with a placeholder there
    eta = 0.4 .+ lam * z' .+ O

    # Dunn-Smyth residual of a discrete response lies between the normal quantiles of F(y - 1) and F(y).
    function in_band(r, d, y)
        lo = quantile(Normal(), cdf(d, y - 1)); hi = quantile(Normal(), cdf(d, y))
        return lo - 1e-8 <= r <= hi + 1e-8
    end

    @testset "Poisson" begin
        Y = [rand(Poisson(exp(eta[t, s]))) for t in 1:p, s in 1:n]
        fit  = fit_gllvm(Y; family = Poisson(), K = 1, mask = M, offset = On)
        fitz = fit_gllvm(Y; family = Poisson(), K = 1, mask = M, offset = Oz)
        @test fit.loglik ≈ fitz.loglik atol = 1e-8
        R = G.residuals(fit, Y; mask = M, rng = MersenneTwister(1))
        @test size(R) == (p, n)
        @test all(isnan, R[.!M])
        @test all(isfinite, R[M])
        mu = G.predict(fit, Y; mask = M)
        @test all(in_band(R[t, s], Poisson(mu[t, s]), Y[t, s]) for t in 1:p, s in 1:n if M[t, s])
        # Pearson: NaN at those cells already; the observed cells match the placeholder fit
        P  = G.residuals(fit, Y; mask = M, type = :pearson)
        Pz = G.residuals(fitz, Y; mask = M, type = :pearson)
        @test all(isnan, P[.!M])
        @test P[M] ≈ Pz[M] atol = 1e-8
        # a finite offset at the unobserved cells: those cells are NaN too (1215), observed cells match
        Rz = G.residuals(fitz, Y; mask = M, rng = MersenneTwister(1))
        @test all(isnan, Rz[.!M]) && all(isfinite, Rz[M])
    end

    @testset "Binomial" begin
        N = fill(6, p, n)
        Y = [rand(Binomial(6, 1 / (1 + exp(-eta[t, s])))) for t in 1:p, s in 1:n]
        fit  = fit_gllvm(Y; family = Binomial(), K = 1, N = N, mask = M, offset = On)
        fitz = fit_gllvm(Y; family = Binomial(), K = 1, N = N, mask = M, offset = Oz)
        @test fit.loglik ≈ fitz.loglik atol = 1e-8
        R = G.residuals(fit, Y; N = N, mask = M, rng = MersenneTwister(1))
        @test size(R) == (p, n)
        @test all(isnan, R[.!M])
        @test all(isfinite, R[M])
        mu = G.predict(fit, Y; N = N, mask = M)
        @test all(in_band(R[t, s], Binomial(6, mu[t, s]), Y[t, s]) for t in 1:p, s in 1:n if M[t, s])
        P  = G.residuals(fit, Y; N = N, mask = M, type = :pearson)
        Pz = G.residuals(fitz, Y; N = N, mask = M, type = :pearson)
        @test all(isnan, P[.!M])
        @test P[M] ≈ Pz[M] atol = 1e-8
        Rz = G.residuals(fitz, Y; N = N, mask = M, rng = MersenneTwister(1))
        @test all(isnan, Rz[.!M]) && all(isfinite, Rz[M])
    end

    @testset "no mask: unchanged" begin
        Y = [rand(Poisson(exp(eta[t, s]))) for t in 1:p, s in 1:n]
        fit = fit_gllvm(Y; family = Poisson(), K = 1, offset = O)
        R1 = G.residuals(fit, Y; rng = MersenneTwister(3))
        R2 = G.residuals(fit, Y; rng = MersenneTwister(3))
        @test R1 == R2 && all(isfinite, R1)
    end
end
