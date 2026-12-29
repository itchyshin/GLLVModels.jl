using GLLVModels, LinearAlgebra, Random, Test

@testset "Ordinary long Gaussian response-kernel fit" begin
    rng = MersenneTwister(3984)
    labels = ["r1", "r2", "r3", "r4"]
    p, n = length(labels), 12
    K = [0.55^abs(i - j) for i in 1:p, j in 1:p]
    x = collect(range(-1.5, 1.5; length = n))
    effects = cholesky(Symmetric(K)).L * [0.5, -0.9, 0.6, -0.3]
    measurements = 0.4 .+ x * effects' .+ 0.15 * randn(rng, n, p)
    data = (; unit = repeat(1:n, p), response = repeat(labels; inner = n),
            x = repeat(x, p), value = vec(measurements))
    slope = :(value ~ 1 + kernel_slope(x | response, K = K))
    equivalent = :(value ~ 1 + kernel_coef(0 + x | response, K, rho = 1))
    options = (; kernel_env = (; K), kernel_labels = labels)
    slope_fit = gllvm(slope, data; options..., se = true)
    errors = predict(slope_fit; se_fit = true)
    fixed_errors = predict(slope_fit; re_form = :zero, var"se.fit" = true)
    @test all(isfinite, errors.se_fit)
    @test all(>(0), errors.se_fit)
    @test errors.se_fit == fixed_errors.var"se.fit"
    @test errors.est == fitted(slope_fit)
    covariance = vcov(slope_fit)
    @test covariance["(Intercept)", "(Intercept)"] ≈ first(errors.se_fit)^2
    @test stderror(slope_fit) ≈ [first(errors.se_fit)]
    @test Matrix(vcov(slope_fit; corr = true)) ≈ ones(1, 1)
    @test_throws ArgumentError predict(slope_fit, data; se_fit = true)
    coefficient_fit = gllvm(equivalent, data; options...)
    @test loglikelihood(slope_fit) ≈ loglikelihood(coefficient_fit) atol = 1e-10
    @test extract_Sigma(slope_fit).Sigma ≈ extract_Sigma(coefficient_fit).Sigma atol = 1e-10
    @test extract_Sigma(coefficient_fit).K_rho == K
    phylo = gllvm(:(value ~ 1 + phylo_coef(0 + x | response, vcv = K, rho = 1)),
                  data; options...)
    animal = gllvm(:(value ~ 1 + animal_coef(0 + x | response, A = K)), data; options...)
    @test extract_Sigma(phylo).K_rho == K + 1e-8I
    @test extract_Sigma(animal).K_rho == extract_Sigma(phylo).K_rho
    @test extract_Sigma(animal).source.type == "animal"
    @test loglikelihood(animal) ≈ loglikelihood(phylo) atol = 1e-10
    animal_slope_fit = gllvm(:(value ~ 1 + animal_slope(x || response, A = K)), data; options...)
    animal_report = extract_Sigma(animal_slope_fit; level = :column_slope)
    @test animal_report.part === :dep
    @test animal_report.predictors == ["x"]
    @test animal_report.source.type == "animal"
    @test loglikelihood(animal_slope_fit) ≈ loglikelihood(animal) atol = 1e-10
    Q = inv(Symmetric(K))
    precision = gllvm(:(value ~ 1 + animal_coef(0 + x | response, Ainv = Q)),
                      data; kernel_env = (; Q), kernel_labels = labels)
    @test extract_Sigma(precision).K_rho ≈ extract_Sigma(animal).K_rho atol = 1e-12 rtol = 0
    @test loglikelihood(precision) ≈ loglikelihood(animal) atol = 1e-10
    @test extract_Sigma(coefficient_fit; level = "column_coef").basis == ["x"]
    @test_throws ArgumentError extract_Sigma(coefficient_fit; level = :column_slope)
    @test nobs(coefficient_fit) == n * p
    @test occursin("Gaussian kernel_coef fit", sprint(print, coefficient_fit))
    display = sprint(show, MIME"text/plain"(), coefficient_fit)
    @test occursin("unit = $n", display)
    @test occursin("Fixed effects: 1", display)
    @test_throws ArgumentError sigma(coefficient_fit)
    @test_throws ArgumentError gllvm(:(value ~ 1 + kernel_slope(x | response, K)), data; options...)
    @test_throws ArgumentError gllvm(slope, (; data..., x = data.x .> 0); options...)
    @test_throws ArgumentError gllvm(:(value ~ 0 + response + kernel_slope(x | response, K = K)),
                                    (; data..., x = ones(n * p)); options...)
    changed = copy(data.x)
    changed[end] += 1
    @test isfinite(loglikelihood(gllvm(slope, (; data..., x = changed); options...)))
    incomplete = (; data..., value = [data.value[1:end-1]; missing])
    @test nobs(gllvm(slope, incomplete; options...)) == n * p - 1
    @test_throws ArgumentError gllvm(:(value ~ 1 + kernel_coef(0 + x | response, K)), data;
                                    kernel_env = (; K = Matrix{Float64}(I, p, p)))
    @test_throws ArgumentError gllvm(:(value ~ 1 + kernel_slope(x | response, K = K) +
                                              kernel_slope(x | response, K = K)), data; options...)
end

@testset "Wide Gaussian response-kernel admission and metadata" begin
    x = collect(range(-1.3, 1.3; length = 16))
    n = length(x)
    rng = MersenneTwister(475)
    wide = (; unit = 1:n, x, r1 = 0.5 .* x .+ 0.2 .* randn(rng, n),
            r2 = -0.7 .* x .+ 0.2 .* randn(rng, n),
            r3 = 0.8 .* x .+ 0.2 .* randn(rng, n),
            r4 = 0.3 .* x .+ 0.2 .* randn(rng, n))
    labels = ["r1", "r2", "r3", "r4"]
    K = [0.5^abs(i - j) for i in 1:4, j in 1:4]
    options = (; kernel_env = (; K), kernel_labels = labels)
    wide_formula = :(responses(r1, r2, r3, r4) ~ 1 + shared(x) +
                       kernel_coef(0 + x | response, K = K, rho = 1))
    Y = hcat(wide.r1, wide.r2, wide.r3, wide.r4)
    long = (; unit = repeat(wide.unit, 4), x = repeat(x, 4),
            response = repeat(labels; inner = n), value = vec(Y))
    long_formula = :(value ~ 0 + response + x + kernel_coef(0 + x | response, K = K, rho = 1))
    fw = gllvm(wide_formula, wide; options...)
    fl = gllvm(long_formula, long; options...)
    @test loglikelihood(fw) ≈ loglikelihood(fl) atol = 1e-9
    @test extract_Sigma(fw) == extract_Sigma(fl)
    reverse_wide = map(reverse, wide)
    alternate = :(responses(r4, r3, r2, r1) ~ 1 + shared(x) +
                    kernel_coef(0 + x | response, K = K, rho = 1))
    reordered = gllvm(alternate, reverse_wide; options...)
    @test loglikelihood(reordered) ≈ loglikelihood(fw) atol = 1e-9
    @test extract_Sigma(reordered).Sigma ≈ extract_Sigma(fw).Sigma atol = 1e-8
    @test extract_Sigma(reordered).source.labels == reverse(labels)
    legacy_formula = :(traits(r1, r2, r3, r4) ~ 1 + shared(x) +
                         kernel_coef(0 + x | trait, K = K, rho = 1))
    legacy = gllvm(legacy_formula, wide; options...)
    @test loglikelihood(legacy) == loglikelihood(fw)
    @test extract_Sigma(legacy).source.grouping == "trait"
    @test_throws ArgumentError gllvm(:(responses(r1, r2, r3, r4) ~ 1 +
        kernel_slope(x | response, K = K)), wide; options...)
    @test_throws ArgumentError gllvm(:(responses(r1, r2, r3, r4) ~ 1 + x +
        kernel_coef(0 + x | response, K = K, rho = 1)), wide; options...)
    @test_throws ArgumentError gllvm(wide_formula, wide; options...,
        column_data = (; response = ["r1", "r1", "r3", "r4"], pathway = ["a", "b", "a", "b"]))
    @test_throws ArgumentError gllvm(wide_formula, wide; options...,
        column_data = (; response = labels, x = [1, 2, 1, 2]))
    @test_throws ArgumentError gllvm(:(responses(r1, r2, r3, r4) ~ 0 + shared(pathway) +
        kernel_coef(0 + x | response, K = K, rho = 1)), wide; options...,
        column_data = (; response = labels, pathway = ["a", "b", "a", "b"]))
end

@testset "IID response-column formula and existing matrix fitter" begin
    rng = MersenneTwister(7410)
    n, p = 20, 12
    x = collect(range(-1.3, 1.3; length = n))
    effects = randn(rng, p)
    Y = 0.4 .+ x * effects' .+ 0.15 .* randn(rng, n, p)
    labels = string.("r", lpad.(1:p, 2, "0"))
    data = (; unit = repeat(1:n, p), x = repeat(x, p),
            response = repeat(labels; inner = n), value = vec(Y))
    formula = :(value ~ 1 + column_coef(0 + x | response))
    fit = gllvm(formula, data)
    native = fit_gaussian_column_coef(permutedims(Y), x, column_coef(:(0 + x | response)); column_labels = labels)
    K = Matrix{Float64}(I, p, p)
    identity = gllvm(:(value ~ 1 + kernel_coef(0 + x | response, K = K, rho = 1)),
                     data; kernel_env = (; K), kernel_labels = labels)
    @test fit.converged
    @test loglikelihood(fit) ≈ loglikelihood(native) atol = 1e-8
    @test loglikelihood(fit) ≈ loglikelihood(identity) atol = 1e-8
    @test extract_Sigma(fit).Sigma ≈ extract_Sigma(native).Sigma atol = 1e-6
    @test extract_Sigma(fit).Sigma ≈ extract_Sigma(identity).Sigma atol = 1e-6
    @test extract_Sigma(fit).source == extract_Sigma(native).source
    fixed = predict(fit; re_form = :zero)
    @test all(==(only(coef(fit))), fixed.est)
    grid = (; unit = [5, n + 1], response = labels[[1, 2]])
    @test predict(fit, grid; re_form = :zero).est == fill(only(coef(fit)), 2)
    @test predict(fit).est == fitted(fit)
    @test_throws ArgumentError predict(fit; type = :prob)
    @test_throws ArgumentError predict(fit, "response")
    first_draws = simulate(fit; nsim = 2, rng = MersenneTwister(71), condition_on_RE = true)
    second_draws = simulate(fit; nsim = 2, rng = MersenneTwister(71), condition_on_RE = true)
    @test first_draws == second_draws
    @test size(first_draws) == (n * p, 2)
    @test_throws ArgumentError gllvm(formula, data; kernel_env = (; K))
    @test_throws ArgumentError gllvm(formula, data; kernel_labels = labels)
    @test_throws ArgumentError gllvm(:(value ~ 1 + column_coef(0 + x | response, rho = 1)), data)
    @test_throws ArgumentError gllvm(:(value ~ 0 + response + column_coef(1 + x | response)), data)
end

@testset "Unavailable response coefficient prediction uncertainty" begin
    n = 12
    x = repeat(range(-1.5, 1.5; length = n), 4)
    rng = MersenneTwister(9)
    group_means = repeat([4.0, -4.0, 2.0, -2.0]; inner = n)
    value = 1 .+ 0.4x .+ randn(rng, length(x)) .+ group_means
    data = (; unit = repeat(1:n, 4), response = repeat(["a", "b", "c", "d"]; inner = n), x, value)
    fit = gllvm(:(value ~ 1 + x + column_coef(1 + x | response)), data; iterations = 0, se = true)
    result = @test_logs (:warn, r"fitted information is not positive definite") predict(fit; se_fit = true)
    @test length(result.se_fit) == nobs(fit)
    @test all(ismissing, result.se_fit)
    @test result.est == predict(fit).est
    covariance = @test_logs (:warn, r"fitted information is not positive definite") vcov(fit)
    @test all(ismissing, covariance)
    @test size(covariance) == (length(coef(fit)), length(coef(fit)))
    @test ismissing(covariance["(Intercept)", "x"])
    se = @test_logs (:warn, r"fitted information is not positive definite") stderror(fit)
    @test all(ismissing, se)
end
