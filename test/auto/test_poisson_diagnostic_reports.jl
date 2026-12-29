using Distributions, GLLVModels, Random, Test

@testset "Poisson residual reports and predictive plots" begin
    rng = Xoshiro(1509)
    scores = randn(rng, 35)
    means = exp.([1.4, 1.7, 1.5] .+ [0.7, -0.6, 0.8] * scores')
    y = rand.(Ref(rng), Poisson.(means))
    data = (; unit = axes(y, 2), a = y[1, :], b = y[2, :], c = y[3, :])
    fit = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false)),
                data; family = Poisson(), unit = :unit)
    names = ["a", "b", "c"]
    rows = diagnostic_table(residuals(fit; y, response_names = names, seed = 8))
    @test getproperty(rows, Symbol(".row")) == 1:length(y)
    @test rows.trait == repeat(names, size(y, 2))
    @test rows.observed == vec(y)
    @test all(rows.cdf_lower .<= rows.u .<= rows.cdf_upper)
    @test rows.residual ≈ quantile.(Normal(), rows.u)
    subset = diagnostic_table(residuals(fit; y, response_names = names, response = :b,
                                         seed = 8, scale = :uniform))
    @test getproperty(subset, Symbol(".row")) == 2:3:length(y)
    @test subset.residual == subset.u
    @test subset == diagnostic_table(residuals(fit; y, response_names = names, trait = "b",
                                               seed = 8, scale = :uniform))
    @test_throws ArgumentError residuals(fit; y, response_names = ["a", "a", "c"])
    @test_throws ArgumentError residuals(fit; y, response_names = names, response = :z)
    @test_throws ArgumentError residuals(fit; y, type = :pearson)
    @test_throws DimensionMismatch residuals(fit; y = y[1:2, :])
    @test_throws ArgumentError residuals(fit; y, seed = "8")
    @test size(residuals(fit, y; rng = Xoshiro(8))) == size(y)

    qq = predictive_check(fit; y, response_names = names, seed = 8)
    @test diagnostic_table(qq) == rows
    @test diagnostic_table(qq; table = :row_status) == (; status = ["ok"], n = [length(y)])
    @test length(findall("<circle ", repr(MIME"image/svg+xml"(), qq))) == length(y)

    root = predictive_check(fit; y, type = :rootogram, response_names = names,
                            seed = 5, nsim = 12, max_count = 3)
    bins = diagnostic_table(root)
    @test bins.count_label == repeat(["0", "1", "2", "3", ">3"], 3)
    @test all(==(12), bins.nsim)
    @test sum(bins.observed) == length(y)
    @test sum(bins.expected) ≈ length(y)
    @test bins.root_diff ≈ sqrt.(bins.observed) .- sqrt.(bins.expected)
    @test diagnostic_table(root; table = :row_status) == (; status = ["not_recorded"], n = [15])
    @test length(findall("class=\"count-bin\"", repr(MIME"image/svg+xml"(), root))) == 15
    @test bins == diagnostic_table(predictive_check(fit; y, type = "rootogram",
                                    response_names = names, seed = 5, ndraws = 12, max_count = 3))
    marginal = diagnostic_table(predictive_check(fit; y, type = :rootogram,
                                response_names = names, seed = 5, nsim = 12, max_count = 3,
                                condition_on_RE = false))
    @test marginal.observed == bins.observed
    @test marginal.expected != bins.expected
    @test sum(marginal.expected) ≈ length(y)
    @test_throws ArgumentError predictive_check(fit; y, type = :rootogram, nsim = 1)
    @test_throws ArgumentError predictive_check(fit; y, type = :rootogram, nsim = 3, ndraws = 4)
    @test_throws ArgumentError predictive_check(fit; y, type = :rootogram, max_count = -1)
    @test_throws ArgumentError predictive_check(fit; y, type = :rootogram, mask = falses(size(y)))

    # Native Poisson simulations still take a positional response matrix.
    native = predictive_check(fit, y; nsim = 3, rng = Xoshiro(9))
    @test hasproperty(native, :observed) && hasproperty(native, :sim_mean)
end
