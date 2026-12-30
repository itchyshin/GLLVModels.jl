using GLLVModels, Test, Random, Distributions

# Pull requests that were written apart and now act on the same call. Each case below needs at
# least two of them: missing cells in the post-fit methods (#1508, #1971), the response-support
# check of `predict` (#1513), trial counts given as reals (#1987), the data check and the
# `first_error` field of `confint_lv_effects` (#1036), and the group forms of
# `confirmatory_lambda` (#2112) with the anchor rule for absent groups (#1732).

@testset "Binomial predict: missing cells, support check and real trial counts together" begin
    rng = MersenneTwister(20261225)
    p, n = 4, 40
    z = randn(rng, n)
    N = rand(rng, 3:8, p, n)
    Y = [rand(rng, Binomial(N[t, i], 1 / (1 + exp(-(0.2 * t - 0.5 + 0.8 * z[i]))))) for t in 1:p, i in 1:n]
    M = trues(p, n); M[1, 2] = false; M[3, 5] = false
    Ym = Matrix{Union{Missing, Int}}(Y); Ym[.!M] .= missing
    fit = fit_binomial_gllvm(Ym; K = 1, N = N)
    ref = predict(fit, Y; N = N, mask = M)
    @test all(isfinite, ref)
    @test predict(fit, Ym; N = N) == ref
    Nn = Float64.(N); Nn[.!M] .= NaN
    Nm = Matrix{Union{Missing, Int}}(N); Nm[.!M] .= missing
    for Nx in (Float64.(N), Nn, Nm)
        @test predict(fit, Ym; N = Nx) == ref
        @test getLV(fit, Ym; N = Nx) == getLV(fit, Y; N = N, mask = M)
    end
    # An observed response above its trial count is refused, with missing cells elsewhere in Y.
    Ybad = copy(Ym); Ybad[2, 7] = N[2, 7] + 1
    for Nx in (N, Nn)
        err = try predict(fit, Ybad; N = Nx); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("predict: Y[2, 7]", err.msg)
    end
    # N left out: the fit's stored trial counts are used (refs #1475)
    @test predict(fit, Ym) == ref
end

@testset "Gamma: getLV, predict and residuals agree on missing cells" begin
    rng = MersenneTwister(20261226)
    z = randn(rng, 40)
    Y = [rand(rng, Gamma(4.0, exp(0.3 + 0.6 * z[i]) / 4.0)) for _ in 1:4, i in 1:40]
    M = trues(4, 40); M[2, 3] = false; M[4, 11] = false
    Ym = Matrix{Union{Missing, Float64}}(Y); Ym[.!M] .= missing
    fit = fit_gamma_gllvm(Ym; K = 1)
    @test getLV(fit, Ym) == getLV(fit, Y; mask = M)
    @test predict(fit, Ym) == predict(fit, Y; mask = M)
    @test predict(fit, Ym; type = :link) ≈ fit.β .+ fit.Λ * getLV(fit, Ym; rotate = false)'
    for type in (:dunnsmyth, :pearson)
        R = residuals(fit, Ym; type = type)
        @test isnan.(R) == .!M
        @test isequal(R, residuals(fit, Y; type = type, mask = M))
    end
    @test_throws DimensionMismatch predict(fit, Y; mask = M[:, 1:39])
end

@testset "NB1 and GP-1 predict take a mask and a real N in one call" begin
    rng = MersenneTwister(20261227)
    z = randn(rng, 40)
    Y = [rand(rng, Poisson(exp(0.6 + 0.5 * z[i]))) for _ in 1:4, i in 1:40]
    M = trues(4, 40); M[2, 3] = false
    Ym = Matrix{Union{Missing, Int}}(Y); Ym[2, 3] = missing
    for fitter in (fit_nb1_gllvm, fit_gp1_gllvm)
        fit = fitter(Y; K = 1, mask = M, iterations = 60)
        ref = predict(fit, Y; mask = M)
        @test predict(fit, Y; mask = M, N = ones(4, 40)) == ref
        @test predict(fit, Ym; N = ones(4, 40)) == ref
    end
end

@testset "confint_lv_effects: other data are refused, the fit's own data give first_error" begin
    rng = MersenneTwister(20261228)
    n = 80
    X = randn(rng, n, 1)
    z = 0.8 .* X[:, 1] .+ randn(rng, n)
    Yg = [0.7, -0.5, 0.6, 0.4] * z' .+ 0.5 .* randn(rng, 4, n)
    fg = fit_gaussian_gllvm(Yg; K = 1, X_lv = X)
    cg = confint_lv_effects(fg, Yg, X)
    @test last(keys(cg)) === :first_error
    @test cg.first_error === nothing
    @test_throws ArgumentError confint_lv_effects(fg, Yg[:, reverse(1:n)], X)

    Yo = [1 + (v > -0.6) + (v > 0.6) for v in [0.9, -0.7, 0.8, 0.6] * z' .+ randn(rng, 4, n)]
    fo = fit_ordinal_gllvm(Yo; K = 1, X_lv = X)
    co = confint_lv_effects(fo, Yo, X)
    @test last(keys(co)) === :first_error
    @test co.first_error === nothing
    @test_throws ArgumentError confint_lv_effects(fo, Yo[:, reverse(1:n)], X)
end

@testset "confirmatory_lambda: anchors = :auto skips a group that has no species" begin
    species = ["a1", "a2", "b1"]
    lo = ["absent" => 1, "1" => 1, 2 => 2]
    for g in ([1, 1, 2], [1.0, missing, 2.0])
        auto = @test_logs (:warn, r"no matching species") match_mode = :any confirmatory_lambda(
            species, g, 2; loads_on = lo, anchors = :auto)
        none = @test_logs (:warn, r"no matching species") match_mode = :any confirmatory_lambda(
            species, g, 2; loads_on = lo, anchors = nothing)
        @test isequal(auto, none)
        @test auto[1, 1] == 1 && auto[3, 2] == 1
    end
end
