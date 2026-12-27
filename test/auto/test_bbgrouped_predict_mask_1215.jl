# predict(::BetaBinomialGroupedFit / ::BetaBinomialGroupedCovFit, Y; mask) : the mask reaches
# getLV, and `missing` cells of Y are read as unobserved. Without it a fit made with masked
# cells was predicted using the placeholder values at those cells.
using Test, GLLVModels, Random

@testset "beta-binomial grouped predict: mask and missing cells (1215)" begin
    Random.seed!(11)
    p, n = 4, 60
    Λ = reshape([0.8, -0.6, 0.5, 0.7], p, 1); β = [0.2, -0.3, 0.1, 0.0]
    η = β .+ Λ * randn(1, n)
    N = fill(10, p, n)
    Y = [sum(rand() < 1 / (1 + exp(-η[t, i])) for _ in 1:N[t, i]) for t in 1:p, i in 1:n]
    M = trues(p, n)
    for k in 1:10
        M[1 + mod(3k, p), 1 + mod(7k, n)] = false
    end
    @test count(!, M) >= 8
    group = [1, 1, 2, 2]
    fit = GLLVModels.fit_beta_binomial_gllvm_grouped(Y; K = 1, N = N, group = group, mask = M)

    P = predict(fit, Y; N = N, mask = M)
    @test size(P) == (p, n) && all(isfinite, P)

    # change only the placeholder values in the masked cells (kept within 0..N)
    Y2 = copy(Y); Y2[.!M] .= [mod(3 * y + 5, 11) for y in Y[.!M]]
    @test Y2 != Y
    @test predict(fit, Y2; N = N, mask = M) == P
    @test getLV(fit, Y2; N = N, mask = M) == getLV(fit, Y; N = N, mask = M)
    # without the mask the placeholders leak in (the bug)
    @test maximum(abs, predict(fit, Y2; N = N) .- predict(fit, Y; N = N)) > 1e-6

    # `missing` at the masked cells and no mask gives the same numbers
    Ym = Matrix{Union{Missing, Int}}(Y); Ym[.!M] .= missing
    @test predict(fit, Ym; N = N) == P
    @test predict(fit, Ym; N = N, mask = M) == P
    @test predict(fit, Ym; N = N, type = :link) == predict(fit, Y; N = N, mask = M, type = :link)

    # complete Y, no mask: unchanged path
    @test predict(fit, Y; N = N) == predict(fit, Y; N = N, mask = nothing)

    # covariate sibling
    X = randn(p, n, 1)
    cfit = GLLVModels.fit_beta_binomial_gllvm_grouped_cov(Y; X = X, K = 1, N = N,
                                                         group = group, mask = M)
    Pc = predict(cfit, Y, X; N = N, mask = M)
    @test all(isfinite, Pc)
    @test predict(cfit, Y2, X; N = N, mask = M) == Pc
    @test predict(cfit, Ym, X; N = N) == Pc
    @test maximum(abs, predict(cfit, Y2, X; N = N) .- predict(cfit, Y, X; N = N)) > 1e-6
end
