# `predict` and `residuals` of the Laplace NB2, NB1, GP-1, Beta and Gamma fits take `mask` (as their
# `getLV` does) and read `missing` cells of `Y` as unobserved; `residuals` returns NaN there (#1971).
# Before, `predict(fit, Y; mask = M)` was a MethodError and `predict(fit, Y)` read the placeholder
# stored in a masked cell as data. The ordinal methods already did this; their case guards it.
using Test, GLLVModels, Random, Distributions

const _PFM_P, _PFM_N = 5, 60

# One masked cell in every third site (never the same trait twice in a row), true = observed.
function _pfm_mask()
    M = trues(_PFM_P, _PFM_N)
    for s in 1:3:_PFM_N
        M[mod1(s, _PFM_P), s] = false
    end
    return M
end

function _pfm_eta(rng)
    λ = [0.8, -0.6, 0.5, 0.9, -0.7]
    z = randn(rng, _PFM_N)
    return 0.3 .+ λ * z'
end

function _pfm_data(kind::Symbol, seed::Int)
    rng = MersenneTwister(seed)
    η = _pfm_eta(rng)
    kind === :nb  && return [rand(rng, NegativeBinomial(3.0, 3.0 / (3.0 + exp(e)))) for e in η]
    kind === :nb1 && return [rand(rng, NegativeBinomial(exp(e) / 0.5, 1 / 1.5)) for e in η]
    kind === :gp1 && return [rand(rng, Poisson(exp(e))) for e in η]
    kind === :beta && return [clamp(rand(rng, Beta(1 / (1 + exp(-e)) * 6, (1 - 1 / (1 + exp(-e))) * 6)), 0.02, 0.98) for e in η]
    kind === :gamma && return [rand(rng, Gamma(4.0, exp(e) / 4.0)) for e in η]
    # ordinal: 4 categories by cut points on a noisy latent
    return [1 + (e + 0.7 * randn(rng) > -0.8) + (e + 0.7 * randn(rng) > 0.3) + (e + 0.7 * randn(rng) > 1.4) for e in η]
end

# Dunn-Smyth residuals of the discrete families take an rng; Beta and Gamma are deterministic.
_pfm_rkw(kind, seed) = kind in (:beta, :gamma) ? (;) : (; rng = MersenneTwister(seed))

const _PFM_CASES = (
    (:nb,      "NBFit",      Y -> fit_nb_gllvm(Y; K = 1, mask = _pfm_mask()),      0,   7),
    (:nb1,     "NB1Fit",     Y -> fit_nb1_gllvm(Y; K = 1, mask = _pfm_mask()),     0,   7),
    (:gp1,     "GP1Fit",     Y -> fit_gp1_gllvm(Y; K = 1, mask = _pfm_mask()),     0,   7),
    (:beta,    "BetaFit",    Y -> fit_beta_gllvm(Y; K = 1, mask = _pfm_mask()),    0.5, 0.95),
    (:gamma,   "GammaFit",   Y -> fit_gamma_gllvm(Y; K = 1, mask = _pfm_mask()),   1.0, 40.0),
    (:ordinal, "OrdinalFit", Y -> fit_ordinal_gllvm(Y; K = 1, mask = _pfm_mask()), 1,   4),
)

@testset "post-fit mask" begin
    M = _pfm_mask()
    for (kind, label, fitter, ph0, ph1) in _PFM_CASES
        @testset "$label" begin
            Y0 = _pfm_data(kind, 20261215)
            Y0 = convert(Matrix{eltype(Y0)}, Y0)
            Y0[.!M] .= ph0
            fit = fitter(Y0)
            T = eltype(Y0)
            Y1 = copy(Y0); Y1[.!M] .= T(ph1)          # only the placeholders differ
            Ym = Matrix{Union{Missing, T}}(Y0); Ym[.!M] .= missing

            # (a) the calls run with a mask
            P0 = predict(fit, Y0; mask = M)
            R0 = residuals(fit, Y0; mask = M, _pfm_rkw(kind, 1)...)
            @test size(R0) == size(Y0)

            # (b) the placeholder stored at a masked cell moves nothing
            @test predict(fit, Y1; mask = M) == P0
            R1 = residuals(fit, Y1; mask = M, _pfm_rkw(kind, 1)...)
            @test isequal(R1, R0)

            # (c) `missing` at the masked cells and no mask give the same numbers
            @test predict(fit, Ym) == P0
            @test isequal(residuals(fit, Ym; _pfm_rkw(kind, 1)...), R0)
            @test predict(fit, Ym; mask = M) == P0

            # (d) NaN exactly at the masked cells, finite elsewhere
            @test all(isnan, R0[.!M])
            @test all(isfinite, R0[M])

            # (e) complete Y, no mask: still runs and is finite
            if kind !== :ordinal
                Pc = predict(fit, Y0; type = :link)
                @test all(isfinite, Pc)
            end
            Rc = residuals(fit, Y0; _pfm_rkw(kind, 1)...)
            @test all(isfinite, Rc)

            # fitted values exist at every cell, masked or not
            kind === :ordinal || @test all(isfinite, P0)

            if kind !== :ordinal
                # Pearson residuals follow the same rule
                Rp = residuals(fit, Ym; type = :pearson)
                @test all(isnan, Rp[.!M]) && all(isfinite, Rp[M])
                @test isequal(residuals(fit, Y1; type = :pearson, mask = M), Rp)

                # predict uses the scores getLV gives for the same mask
                Z = getLV(fit, Y0; mask = M, rotate = false)
                @test predict(fit, Ym; type = :link) ≈ fit.β .+ fit.Λ * Z'

                # a `missing` cell cannot be marked observed; a wrong shape is refused
                @test_throws ArgumentError predict(fit, Ym; mask = trues(size(M)))
                @test_throws ArgumentError residuals(fit, Ym; mask = trues(size(M)))
                @test_throws DimensionMismatch predict(fit, Y0; mask = M[:, 1:end-1])

                # a type that allows `missing` but holds none is the complete matrix
                Yu = Matrix{Union{Missing, T}}(Y0)
                @test predict(fit, Yu) == predict(fit, Y0)
            end
            # a NaN stored at a masked cell moves nothing (NB2 takes whole-number floats)
            if kind in (:nb, :beta, :gamma)
                Yn = Matrix{Float64}(Y0); Yn[.!M] .= NaN
                @test predict(fit, Yn; mask = M) ≈ P0
                @test isequal(isnan.(residuals(fit, Yn; mask = M, _pfm_rkw(kind, 1)...)), .!M)
            end
        end
    end
end
