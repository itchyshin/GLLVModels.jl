using GLLVModels, Test, Random, Distributions

# vcov on a covariate fit without its design used to stop with a message about `confint`.
@testset "vcov(fit, Y) on a covariate fit without X (refs #1555)" begin
    Random.seed!(1555)
    p, K, n = 4, 1, 60
    x = randn(n)
    X = reshape(repeat(x', p), p, n, 1)
    η = 0.5 .+ 0.5 .* x' .+ 0.3 .* randn(p, K) * randn(K, n)
    Y = [rand(Poisson(exp(η[t, s]))) for t in 1:p, s in 1:n]
    fit = fit_gllvm_cov(Y; family = Poisson(), X = X, K = K)
    fitg = fit_nb_gllvm_grouped_cov(Y; X = X, K = K, group = [1, 1, 2, 2], iterations = 40)

    for f in (fit, fitg)
        err = try
            vcov(f, Y)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("vcov(fit, Y; X=X)", err.msg)
        @test occursin(string(nameof(typeof(f))), err.msg)
        @test !occursin("confint", err.msg)
    end

    V = vcov(fit, Y; X = X)
    m = length(fit.β) + count(!, fit.γ_fixed) + p * K - div(K * (K - 1), 2)
    @test size(V) == (m, m)
    @test all(isfinite, V)
end
