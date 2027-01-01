# `confint(fit, Y; N = ..., X = ...)` on the covariate, row-effect and quadratic fits read the
# trial counts and the design inside the objective's `try`. A Binomial fit made with several
# trials and called without `N`, an `N` of another size, or a design `X` with another number
# of traits or units all came back as all-NaN standard errors and bounds with
# `pd_hessian = false` and no message. They are now ArgumentErrors.
using Test
using GLLVModels
using Random
using Distributions: Binomial, Poisson

_refused(f) = try
    f(); nothing
catch e
    e
end

@testset "confint: trial counts and design shape are checked (covariate, row and quadratic fits)" begin
    rng = MersenneTwister(3)
    p, n, K = 4, 100, 1
    N = fill(10, p, n)
    b = [-0.2, 0.3, 0.1, -0.4]; lam = [0.7, -0.5, 0.4, 0.3]
    X = randn(rng, p, n, 1)
    z = randn(rng, n)
    binom(eta) = [rand(rng, Binomial(10, 1 / (1 + exp(-eta[t, s])))) for t in 1:p, s in 1:n]
    Yrow = binom(b .+ lam .* z' .+ 0.5 .* randn(rng, 1, n))
    Ycov = binom(b .+ 0.5 .* X[:, :, 1] .+ lam .* z')

    @testset "GllvmCovFit (Binomial)" begin
        fit = fit_gllvm_cov(Ycov; family = Binomial(), X = X, K = K, N = N)
        ok = confint(fit, Ycov; N = N, X = X)
        @test ok.pd_hessian && all(isfinite, ok.se)
        e = _refused(() -> confint(fit, Ycov; X = X))                         # N omitted
        @test e isa ArgumentError
        e isa ArgumentError && @test occursin("N", e.msg) && occursin("trial", e.msg)
        e isa ArgumentError && @test !occursin("does not store", e.msg)
        # A larger N or X used to be read by its leading p×n block; it is now refused.
        @test _refused(() -> confint(fit, Ycov; N = hcat(N, N), X = X)) isa ArgumentError
        @test _refused(() -> confint(fit, Ycov; N = N, X = cat(X, X; dims = 2))) isa ArgumentError
        @test _refused(() -> confint(fit, Ycov; N = fill(10, 3, 3), X = X)) isa ArgumentError
        @test _refused(() -> confint(fit, Ycov; N = fill(5, p, n), X = X)) isa ArgumentError   # y > N
        @test _refused(() -> confint(fit, Ycov; N = N, X = randn(rng, p, n - 7, 1))) isa ArgumentError
        @test _refused(() -> confint(fit, Ycov; N = N, X = randn(rng, p + 1, n, 1))) isa ArgumentError
        @test _refused(() -> confint(fit, Ycov; N = N, X = randn(rng, p, n, 3))) isa ArgumentError
        @test _refused(() -> vcov(fit, Ycov; X = X)) isa ArgumentError
        @test _refused(() -> confint(fit, Ycov; X = X, method = :profile, parm = "beta[1]")) isa ArgumentError
    end

    @testset "GllvmCovFit (Poisson): N is not needed and a wrong design is refused" begin
        Yp = [rand(rng, Poisson(exp(0.8 + 0.3 * X[t, s, 1] + lam[t] * z[s] / 2))) for t in 1:p, s in 1:n]
        fit = fit_gllvm_cov(Yp; family = Poisson(), X = X, K = K)
        ok = confint(fit, Yp; X = X)
        @test ok.pd_hessian && all(isfinite, ok.se)
        @test _refused(() -> confint(fit, Yp; X = randn(rng, p, n + 2, 1))) isa ArgumentError
    end

    @testset "RowRandomFit (Binomial)" begin
        fit = fit_row_random_gllvm(Yrow; family = Binomial(), K = K, N = N)
        ok = confint(fit, Yrow; N = N)
        @test ok.pd_hessian && all(isfinite, ok.se)
        e = _refused(() -> confint(fit, Yrow))
        @test e isa ArgumentError
        e isa ArgumentError && @test occursin("confint(fit, Y; N = N)", e.msg)
        @test _refused(() -> confint(fit, Yrow; N = fill(10, 3, 3))) isa ArgumentError
        @test _refused(() -> confint(fit, Yrow; method = :bootstrap, n_boot = 12)) isa ArgumentError
    end

    @testset "QuadraticFit and RowEffectFit (Binomial)" begin
        fq = fit_quadratic_gllvm(Yrow; family = Binomial(), K = K, N = N)
        @test all(isfinite, confint(fq, Yrow; N = N).estimate)
        @test _refused(() -> confint(fq, Yrow)) isa ArgumentError
        @test _refused(() -> confint(fq, Yrow; N = fill(10, p, n - 1))) isa ArgumentError
        fr = fit_roweffect_gllvm(Yrow[:, 1:30]; family = Binomial(), K = K, N = N[:, 1:30])
        @test all(isfinite, confint(fr, Yrow[:, 1:30]; N = N[:, 1:30]).estimate)
        @test _refused(() -> confint(fr, Yrow[:, 1:30])) isa ArgumentError
        @test _refused(() -> confint(fr, Yrow[:, 1:30]; N = N)) isa ArgumentError
    end

    @testset "ZIPCovFit: design shape" begin
        Yz = [rand(rng) < 0.25 ? 0 : rand(rng, Poisson(exp(0.9 + 0.3 * X[t, s, 1] + lam[t] * z[s] / 2)))
              for t in 1:p, s in 1:n]
        fit = fit_zip_gllvm_cov(Yz; X = X, K = K, iterations = 120)
        @test all(isfinite, confint(fit, Yz; X = X).estimate)
        @test _refused(() -> confint(fit, Yz; X = randn(rng, p, n - 5, 1))) isa ArgumentError
        @test _refused(() -> confint(fit, Yz; X = randn(rng, p + 2, n, 1))) isa ArgumentError
    end
end
