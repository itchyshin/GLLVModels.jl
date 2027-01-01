using GLLVModels, LinearAlgebra, Statistics, Test

@testset "Column-coefficient covariance starts" begin
    y = [-3.0 -2 -1 0 1 2; 1 2 4 3 1 0; -2 3 7 6 0 4]
    x = collect(-2.5:2.5)
    starts = std(y) .* (0.25, 0.5, 1.0)

    # The fit runs on basis columns of unit root mean square, so the start is
    # sd^2 * I on that scale and is reported in the units of the predictors.
    D = Diagonal([1.0, sqrt(mean(abs2, x))])

    for formula in (:(1 + x | trait), :(1 + x || trait))
        fit = fit_gaussian_column_coef(y, x, column_coef(formula); iterations=0)
        @test any(sd -> D * fit.Sigma * D ≈ sd^2 * I(2), starts)
    end
end

@testset "Column-coefficient likelihood with small residual variance" begin
    σ2 = 1e-18
    y = [1.0 0.0]
    z = reshape([1.0, 0.0], 2, 1)
    loglik = GLLVModels._column_coef_marginal_loglik(
        y, zeros(2, 0), z, Float64[], ones(1, 1), σ2)
    expected = -0.5 * (2log(2π) + log(σ2) + log1p(σ2) + inv(1 + σ2))
    @test abs(loglik - expected) <= 1e-6 + 1e-4 * max(abs(loglik), abs(expected))
end

@testset "Column-coefficient overlap check uses the compact design" begin
    overlap = GLLVModels._column_coef_fixed_overlap
    n = 40
    X = ones(n, 1)
    Z = reshape(ones(n), n, 1)
    basis = ["(Intercept)"]
    @test_throws ArgumentError overlap(X, Z, 1, basis)
    @test isnothing(overlap(X, Z, 3, basis))
    @test_throws ArgumentError overlap(X, zeros(n, 1), 3, basis)

    # Warm the same method before measuring. The expanded basis alone uses 3.2 MB.
    overlap(X, Z, 100, basis)
    bytes = @allocated overlap(X, Z, 100, basis)
    @test bytes < 400_000
end
