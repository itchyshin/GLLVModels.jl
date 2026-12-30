# Behaviour that only exists once items 5, 6, 8 and 11 are together (refs #1139, #736, #1225).
# (1) a Tweedie fit with one power per species reads `missing` cells after fitting, as the
#     other grouped fits do;
# (2) a weighted per-variance Gaussian fit gets the zero-unique-variance verdict and keeps
#     its weights;
# (3) `confint` on a shared Tweedie fit with a stored offset and `missing` cells.
using Test
using GLLVModels
using Random

@testset "per-species-power Tweedie fit reads missing cells" begin
    G = GLLVModels
    rng = Xoshiro(20261226)
    p, n = 3, 40
    β = [0.4, 0.1, 0.6]
    λ = [0.5, -0.3, 0.4]
    z = randn(rng, n)
    Y = Matrix{Union{Missing, Float64}}(
        [G._tweedie_sample(exp(β[t] + λ[t] * z[s]), 1.0, 1.5, rng) for t in 1:p, s in 1:n])
    Y[1, 2] = missing
    Y[3, 7] = missing
    f = fit_tweedie_gllvm_grouped(Y; K = 1, power_group = :species)
    @test f isa TweediePerTraitPowerFit
    mask = .!ismissing.(Y)
    Yf = Float64.(coalesce.(Y, 1e-6))
    @test getLV(f, Y) ≈ getLV(f, Yf; mask = mask)
    μ = predict(f, Y)
    @test all(isfinite, μ)
    @test μ ≈ predict(f, Yf; mask = mask)
    R = residuals(f, Y; type = :pearson)
    @test isnan(R[1, 2]) && isnan(R[3, 7])
    @test count(isnan, R) == 2
    @test_throws DimensionMismatch getLV(f, Y[1:2, :])
end

@testset "weighted per-variance Gaussian fit: zero unique variance" begin
    rng = Xoshiro(20261226)
    p, n = 4, 60
    z = randn(rng, n)
    Y = [0.8, -0.6, 0.7, 0.5] .* z' .+ 0.7 .* randn(rng, p, n)
    Y[2, :] .= 1.5                         # one trait with the same value everywhere
    W = fill(2.0, p, n)
    W[1, 3] = 0.0
    f = @test_logs (:warn, r"unique variance ended at zero") match_mode = :any fit_gaussian_pervar_gllvm(
        Y; K = 1, weights = W, fixed_residual_sd = 0.5)
    @test !f.converged
    @test f.weights == W
    @test_throws ArgumentError GLLVModels.loglikelihood(f)
end

@testset "confint: Tweedie fit with a stored offset and missing cells" begin
    G = GLLVModels
    rng = Xoshiro(20261227)
    p, n = 3, 60
    β = [0.5, 0.2, 0.8]
    λ = [0.5, -0.4, 0.3]
    O = 0.4 .* randn(rng, p, n)
    z = randn(rng, n)
    Y = Matrix{Union{Missing, Float64}}(
        [G._tweedie_sample(exp(β[t] + O[t, s] + λ[t] * z[s]), 1.0, 1.5, rng)
         for t in 1:p, s in 1:n])
    Y[2, 5] = missing
    Y[3, 11] = missing
    f = fit_gllvm(Y; family = G.TweedieED(1.0, 1.5), K = 1, offset = O)
    @test f.converged
    @test f.offset == O
    a = confint(f, Y)
    b = confint(f, Y; offset = O)
    @test all(isfinite, a.lower) && all(isfinite, a.upper)
    @test a.lower ≈ b.lower
    @test a.upper ≈ b.upper
    @test_throws ArgumentError confint(f, Y; offset = zeros(p, n))
end
