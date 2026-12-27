# fit_beta_binomial_gllvm_grouped / _grouped_cov: a masked cell of Y that holds NaN or a
# non-integer value must not reach Integer.(...). The ungrouped fitter already replaced
# masked cells (`_sanitize_unobserved`); the grouped ones replaced only `missing`.
using Test, GLLVModels, Random

@testset "beta-binomial grouped fitters: masked NaN / non-integer cell (f8-10-1214)" begin
    Random.seed!(1)
    p, n = 4, 60
    Λ = reshape([0.8, -0.6, 0.5, 0.7], p, 1); β = [0.2, -0.3, 0.1, 0.0]
    η = β .+ Λ * randn(1, n)
    N = fill(8, p, n)
    Y = [sum(rand() < 1 / (1 + exp(-η[t, i])) for _ in 1:N[t, i]) for t in 1:p, i in 1:n]
    mask = trues(p, n); mask[2, 3] = false
    Ymiss = Matrix{Union{Missing, Int}}(Y); Ymiss[2, 3] = missing
    X = randn(p, n, 1)

    ref = GLLVModels.fit_beta_binomial_gllvm_grouped(Ymiss; K = 1, N = N)
    refx = GLLVModels.fit_beta_binomial_gllvm_grouped_cov(Ymiss; X = X, K = 1, N = N)
    @test isfinite(ref.loglik)
    for bad in (NaN, 2.5, 99.0, -1.0)
        Yf = Float64.(Y); Yf[2, 3] = bad
        f = GLLVModels.fit_beta_binomial_gllvm_grouped(Yf; K = 1, N = N, mask = mask)
        # the masked cell's value never enters the fit: identical to the `missing` fit
        @test f.loglik == ref.loglik
        @test f.β == ref.β && f.Λ == ref.Λ && f.φ == ref.φ
        fx = GLLVModels.fit_beta_binomial_gllvm_grouped_cov(Yf; X = X, K = 1, N = N, mask = mask)
        @test fx.loglik == refx.loglik
        @test fx.γ == refx.γ
    end
    # an OBSERVED NaN / non-integer cell is still refused with an ArgumentError
    Yf = Float64.(Y); Yf[1, 1] = NaN
    @test_throws ArgumentError GLLVModels.fit_beta_binomial_gllvm_grouped(Yf; K = 1, N = N, mask = mask)
    Yf[1, 1] = 2.5
    @test_throws ArgumentError GLLVModels.fit_beta_binomial_gllvm_grouped_cov(Yf; X = X, K = 1, N = N, mask = mask)
end
