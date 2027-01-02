using GLLVModels, Test, Random, Distributions

# stderror / coeftable / coef_table on a covariate fit without its design used to
# stop with a message about `confint`.
@testset "missing X names the caller (refs #1555)" begin
    Random.seed!(1555)
    p, K, n = 4, 1, 60
    x = randn(n)
    X = reshape(repeat(x', p), p, n, 1)
    η = 0.5 .+ 0.5 .* x' .+ 0.3 .* randn(p, K) * randn(K, n)
    Y = [rand(Poisson(exp(η[t, s]))) for t in 1:p, s in 1:n]
    fit = fit_gllvm_cov(Y; family = Poisson(), X = X, K = K)
    fitg = fit_nb_gllvm_grouped_cov(Y; X = X, K = K, group = [1, 1, 2, 2], iterations = 40)

    message(f) = try
        f()
        ""
    catch e
        e isa ArgumentError ? e.msg : rethrow()
    end

    for f in (fit, fitg), (name, call) in (("stderror", () -> stderror(f, Y)),
                                           ("coeftable", () -> coeftable(f, Y)),
                                           ("coef_table", () -> coef_table(f, Y)))
        msg = message(call)
        @test occursin("$name(fit, Y; X=X)", msg)
        @test occursin(string(nameof(typeof(f))), msg)
        @test !occursin("confint", msg)
    end
    @test occursin("stderror(fit, Y; X=X)", message(() -> stderror(fit, Y; parm = "beta")))
    @test occursin("confint", message(() -> confint(fit, Y)))

    @test length(stderror(fit, Y; X = X)) == length(fit.γ)
    @test coeftable(fit, Y; X = X) !== nothing
end
