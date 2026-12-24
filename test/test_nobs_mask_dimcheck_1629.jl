# Validate `mask` dimensions against `size(Y)` in `StatsAPI.nobs(fit, Y; mask=...)`
# and hence `StatsAPI.bic(fit, Y; mask=...)`, throwing `DimensionMismatch` instead of
# silently returning `count(mask)` or a wrong BIC (refs #1629).

using GLLVModels, Test, Random, Distributions
using GLLVModels: StatsAPI

function _check_mask_dimcheck_matrix(fit, Y::AbstractMatrix)
    p, n = size(Y)

    # Unmasked default behavior unchanged
    @test nobs(fit, Y) == p * n
    @test bic(fit, Y) ≈ bic(fit, p * n)

    # Valid masks matching size(Y): all-true and partial
    full_mask = trues(p, n)
    @test nobs(fit, Y; mask = full_mask) == p * n
    @test bic(fit, Y; mask = full_mask) ≈ bic(fit, p * n)

    partial_mask = trues(p, n)
    partial_mask[1, 1] = false
    partial_mask[p, n] = false
    expected_obs = count(partial_mask)
    @test expected_obs == p * n - 2
    @test nobs(fit, Y; mask = partial_mask) == expected_obs
    @test bic(fit, Y; mask = partial_mask) ≈ bic(fit, expected_obs)

    # Mismatched mask dimensions must throw DimensionMismatch for both nobs and bic
    bad_masks = (
        trues(p, n + 1),
        trues(p + 1, n),
        trues(n, p),
        trues(p * n),
    )
    for bad in bad_masks
        @test_throws DimensionMismatch nobs(fit, Y; mask = bad)
        @test_throws DimensionMismatch bic(fit, Y; mask = bad)
    end

    # Error message reports both mask size and Y size
    err = try
        nobs(fit, Y; mask = trues(p, n + 1))
        nothing
    catch e
        e
    end
    @test err isa DimensionMismatch
    msg = sprint(showerror, err)
    @test occursin(string((p, n + 1)), msg)
    @test occursin(string((p, n)), msg)
    return nothing
end

@testset "nobs/bic mask dimension validation (#1629)" begin
    rng = MersenneTwister(1629)
    p, K, n = 3, 1, 16
    Λ = 0.4 .* randn(rng, p, K)
    Z = randn(rng, K, n)

    @testset "PoissonFit (AnyGllvmFit)" begin
        η = 0.8 .+ Λ * Z
        Y_pois = [rand(rng, Poisson(exp(η[t, s]))) for t in 1:p, s in 1:n]
        fit_pois = fit_poisson_gllvm(Y_pois; K = K, iterations = 30)
        @test fit_pois isa PoissonFit
        _check_mask_dimcheck_matrix(fit_pois, Y_pois)
    end

    @testset "GllvmFit (Gaussian, AnyGllvmFit)" begin
        Y_gauss = Λ * Z .+ 0.3 .* randn(rng, p, n)
        fit_gauss = fit_gaussian_gllvm(Y_gauss; K = K, iterations = 30)
        @test fit_gauss isa GllvmFit
        _check_mask_dimcheck_matrix(fit_gauss, Y_gauss)
    end

    @testset "_IcAghqFit (NBGroupedAGHQFit, aghq = 1)" begin
        η = 0.8 .+ Λ * Z
        Y_nb = [rand(rng, NegativeBinomial(4.0, 4.0 / (4.0 + exp(η[t, s])))) for t in 1:p, s in 1:n]
        fit_aghq = fit_gllvm(Y_nb; family = NegativeBinomial(), K = K,
                             disp_group = :species, aghq = 1, iterations = 30)
        @test fit_aghq isa GLLVModels.NBGroupedAGHQFit
        _check_mask_dimcheck_matrix(fit_aghq, Y_nb)
    end

    @testset "_IcExtraFit (QuadraticFit and MixedFamilyFit)" begin
        Y_dummy = zeros(Float64, p, n)
        fit_quad = QuadraticFit(
            Poisson(), zeros(p), ones(p, K), zeros(p, K),
            NaN, LogLink(), -100.0, true, 10,
        )
        _check_mask_dimcheck_matrix(fit_quad, Y_dummy)

        fit_mixed = MixedFamilyFit(
            zeros(p), ones(p, K), Any[Poisson() for _ in 1:p],
            GLLVModels.Link[LogLink() for _ in 1:p], fill(NaN, p),
            zeros(Int, p), 0, LogLink(), -100.0, true, 10,
        )
        _check_mask_dimcheck_matrix(fit_mixed, Y_dummy)
    end

    @testset "Vector response (MultinomialFit, #1164 compatibility)" begin
        y_vec = repeat([1, 2, 3, 2], 10)
        nv = length(y_vec)
        fit_mult = fit_multinomial_gllvm(y_vec)
        @test fit_mult isa MultinomialFit
        @test nobs(fit_mult, y_vec) == nv
        @test nobs(fit_mult, y_vec; mask = trues(nv)) == nv
        @test nobs(fit_mult, y_vec; mask = trues(nv, 1)) == nv
        m_vec = trues(nv)
        m_vec[1] = false
        m_vec[end] = false
        @test nobs(fit_mult, y_vec; mask = m_vec) == nv - 2
        @test_throws DimensionMismatch nobs(fit_mult, y_vec; mask = trues(nv + 1))
        @test_throws DimensionMismatch nobs(fit_mult, y_vec; mask = trues(nv, 2))
    end
end
