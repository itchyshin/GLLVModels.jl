using Test, GLLVModels, Random, Distributions
const G = GLLVModels

# loglikelihood / dof / aic / bic / nobs for the four AGHQ-only fit types (Q-F8-7).
# `aghq = 1` returns the AGHQ type holding the Laplace estimate, so no AGHQ run is needed.
@testset "loglikelihood/aic/bic for the AGHQ-only fit types (Q-F8-7)" begin
    rng = MersenneTwister(20261215)
    p, n = 4, 20
    z = randn(rng, n)
    β = [0.3, 0.6, 0.1, 0.5]; λ = [0.8, -0.6, 0.5, -0.4]
    Ynb = [rand(rng, NegativeBinomial(4.0, 4.0 / (4.0 + exp(β[t] + λ[t] * z[s])))) for t in 1:p, s in 1:n]
    Ytw = [exp(β[t] + λ[t] * z[s]) * rand(rng, Gamma(2.0, 0.5)) * (rand(rng) < 0.8) for t in 1:p, s in 1:n]
    Ydg = Ytw
    Yor = [1 + count(<(rand(rng)), [1 / (1 + exp(-(c - 2.5 - λ[t] * z[s]))) for c in 1:3]) for t in 1:p, s in 1:n]
    Yor[:, 1] .= 1; Yor[:, 2] .= 4
    # Free parameters counted by hand (4 intercepts + 4 loadings at K = 1 in every row):
    #   NB2 + 4 dispersions; Tweedie + 4 dispersions + 4 powers;
    #   Delta-Gamma (shared predictor, disp_group = :species) + 4 shapes;
    #   ordinal, 4 categories in every trait + 4 * (4 - 2) cutpoints.
    k_hand = Dict("NB2" => 12, "Tweedie" => 16, "DeltaGamma" => 12, "Ordinal" => 16)
    @test all(maximum(Yor[t, :]) == 4 for t in 1:p)
    fits = (
        ("NB2", fit_gllvm(Ynb; family = NegativeBinomial(), K = 1, disp_group = :species, aghq = 1), Ynb, G.NBGroupedAGHQFit),
        ("Tweedie", fit_gllvm(Ytw; family = G.TweedieED(1.0, 1.5), K = 1, disp_group = :species, aghq = 1, power_group = :species, iterations = 3), Ytw, G.TweedieGroupedAGHQFit),
        ("DeltaGamma", fit_gllvm(Ydg; family = G.DeltaGamma(), K = 1, predictor = :shared, disp_group = :species, aghq = 1, iterations = 3), Ydg, G.DeltaGammaAGHQFit),
        ("Ordinal", fit_gllvm(Yor; family = G.Ordinal(), K = 1, aghq = 1), Yor, G.OrdinalPerTraitAGHQFit),
    )
    for (label, f, Y, T) in fits
        @testset "$label" begin
            @test f isa T
            k = k_hand[label]
            @test G._nparams(f) == k
            @test length(f.theta_packed) == k
            ll = f.loglik
            @test dof(f) == k
            @test loglikelihood(f) == ll
            @test aic(f) ≈ 2k - 2ll
            @test nobs(f, Y) == length(Y)
            @test nobs(f, Y; mask = trues(size(Y)...)) == length(Y)
            # this method checks the mask size as the other matrix methods do (#1629)
            part = trues(p, n); part[1, 1] = false; part[3, 7] = false
            @test nobs(f, Y; mask = part) == nobs(f, Y; mask = vec(part)) == length(Y) - 2
            @test bic(f, Y; mask = part) == bic(f, length(Y) - 2)
            for bad in (trues(p, n + 1), trues(n, p), trues(p * n - 1))
                @test_throws DimensionMismatch nobs(f, Y; mask = bad)
                @test_throws DimensionMismatch bic(f, Y; mask = bad)
            end
            @test bic(f, Y) ≈ k * log(length(Y)) - 2ll
            @test bic(f, 17) ≈ k * log(17) - 2ll
        end
    end
end
