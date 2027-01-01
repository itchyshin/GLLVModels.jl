# Beta-binomial marginals and getLV: shapes were not checked and the site loops run under
# @inbounds with the trait count taken from Λ. Fewer Λ rows than Y rows dropped traits with
# no message; a short N / mask / offset was read out of bounds. getLV without the fit's N
# reached loggamma of a negative number (raw DomainError).
using Test, GLLVModels, Random
const _GB810 = GLLVModels

@testset "beta-binomial marginals / getLV check shapes and trials (f8-10-1214)" begin
    Random.seed!(1)
    p, n = 4, 40
    Λ = reshape([0.8, -0.6, 0.5, 0.7], p, 1); β = [0.2, -0.3, 0.1, 0.0]
    η = β .+ Λ * randn(1, n)
    N = fill(8, p, n)
    Y = [sum(rand() < 1 / (1 + exp(-η[t, i])) for _ in 1:N[t, i]) for t in 1:p, i in 1:n]
    M = _GB810.betabinomial_marginal_loglik_laplace
    MG = _GB810.betabinomial_grouped_marginal_loglik_laplace
    base = M(Y, N, Λ, β, 12.0)
    @test isfinite(base)
    @test M(Y, N, Λ, β, 12.0; mask = trues(p, n), offset = zeros(p, n)) == base
    @test MG(Y, N, Λ, β, fill(12.0, p)) ≈ base rtol = 1e-12
    for f in (M, MG)
        φ = f === M ? 12.0 : fill(12.0, p)
        φ3 = f === M ? 12.0 : fill(12.0, 3)
        @test_throws DimensionMismatch f(Y, N, Λ[1:3, :], β[1:3], φ3)       # used to drop trait 4
        @test_throws DimensionMismatch f(Y, N, Λ, β[1:3], φ)
        @test_throws DimensionMismatch f(Y, N[:, 1:(n - 5)], Λ, β, φ)        # used to read past N
        @test_throws DimensionMismatch f(Y, N, Λ, β, φ; mask = trues(p, n - 5))
        @test_throws DimensionMismatch f(Y, N, Λ, β, φ; offset = zeros(p, n - 5))
    end

    fit = _GB810.BetaBinomialFit(β, Λ, _GB810.LogitLink(), 12.0, base, true, 1)
    Z = getLV(fit, Y; N = N)
    @test size(Z) == (n, 1) && all(isfinite, Z)
    err = try getLV(fit, Y); nothing catch e; e end        # N omitted on a counts fit
    @test err isa ArgumentError
    @test occursin("N", sprint(showerror, err))
    @test_throws ArgumentError predict(fit, Y)
    @test_throws DimensionMismatch getLV(fit, Y; N = N[:, 1:(n - 5)])
    Yb = Int.(Y .> 4)                                       # a genuine one-trial response still works
    @test all(isfinite, getLV(fit, Yb))

    # A masked cell may hold anything: with `mask` it is not read, and the scores and fitted
    # values are those of any other value there. Without `mask` it is refused, and the message
    # names `mask`.
    M1 = trues(p, n); M1[2, 3] = false
    Zm = getLV(fit, Y; N = N, mask = M1)
    Pm = predict(fit, Y; N = N, mask = M1)
    @test getLV(fit, Y; N = N, mask = trues(p, n)) == Z
    @test Zm[3, :] != Z[3, :]                               # the mask reaches the mode search
    @test Zm[setdiff(1:n, 3), :] == Z[setdiff(1:n, 3), :]
    for bad in (NaN, -1.0)
        Yh = float.(Y); Yh[2, 3] = bad
        @test getLV(fit, Yh; N = N, mask = M1) == Zm
        @test predict(fit, Yh; N = N, mask = M1) == Pm
        for f in (getLV, predict)
            e = try f(fit, Yh; N = N); nothing catch err; err end
            @test e isa ArgumentError && occursin("Y[2, 3] = $bad", e.msg) && occursin("`mask`", e.msg)
        end
    end
    @test all(isfinite, Pm)
    @test_throws DimensionMismatch getLV(fit, Y; N = N, mask = trues(p, n - 5))

    gfit = _GB810.BetaBinomialGroupedFit(β, Λ, fill(12.0, p), collect(1:p), _GB810.LogitLink(), base, true, 1)
    @test getLV(gfit, Y; N = N) ≈ Z rtol = 1e-10
    @test_throws ArgumentError getLV(gfit, Y)
    @test_throws DimensionMismatch getLV(gfit, Y; N = N, mask = trues(p, n - 5))
    mask = trues(p, n); mask[1, 1] = false
    Ym = copy(Y); Ym[1, 1] = 99                              # masked cell: not checked against N
    @test all(isfinite, getLV(gfit, Ym; N = N, mask = mask))

    X = randn(p, n, 1)
    cfit = _GB810.BetaBinomialGroupedCovFit(β, [0.3], [false], Λ, fill(12.0, p), collect(1:p),
                                             _GB810.LogitLink(), base, true, 1)
    @test all(isfinite, getLV(cfit, Y, X; N = N))
    @test_throws DimensionMismatch getLV(cfit, Y, X[:, 1:(n - 5), :]; N = N)   # used to read past Xγ
    @test_throws DimensionMismatch getLV(cfit, Y[1:3, :], X[1:3, :, :]; N = N[1:3, :])
    @test_throws ArgumentError getLV(cfit, Y, X)

    # predict for the grouped fits takes the mask too.
    for (f, a) in ((gfit, ()), (cfit, (X,))), bad in (NaN, -1.0)
        Yh = float.(Y); Yh[2, 3] = bad
        Pg = predict(f, Yh, a...; N = N, mask = M1)
        @test Pg == predict(f, Y, a...; N = N, mask = M1) && all(isfinite, Pg)
        @test_throws ArgumentError predict(f, Yh, a...; N = N)
    end
end
