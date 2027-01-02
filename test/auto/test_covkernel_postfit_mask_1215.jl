# Q-F21-7 / Q-F12-D5 (G5, 15 Dec 2026): `getLV`, `predict` and `fitted` of the covariate-kernel fits
# (GllvmCovFit, RowEffectFit, GllvmSpeciesCovFit, FourthCornerFit) take `mask` and read `missing`
# cells of `Y` as unobserved. Before, the fit dropped masked cells but the post-fit mode search read
# every cell, so the placeholder stored at a masked cell moved the latent scores and the link-scale
# prediction; `mask = M` was a MethodError and so was `missing` in `Y` (refs #1409).
using Test, GLLVModels, Random, Distributions

const _CKM_P, _CKM_N = 5, 50

# 30 masked cells (6 per trait), true = observed.
function _ckm_mask()
    M = trues(_CKM_P, _CKM_N)
    for t in 1:_CKM_P, j in 1:6
        M[t, mod1(7 * j + 3 * t, _CKM_N)] = false
    end
    return M
end

function _ckm_data(binom::Bool)
    rng = MersenneTwister(1215)
    λ = [0.8, -0.6, 0.5, 0.9, -0.7]
    z = randn(rng, _CKM_N)
    x = randn(rng, _CKM_P, _CKM_N, 1)
    η = 0.4 .+ 0.5 .* x[:, :, 1] .+ λ * z'
    Y = binom ? [rand(rng, Binomial(30, 1 / (1 + exp(-e)))) for e in η] :
                [rand(rng, Poisson(exp(e))) for e in η]
    return Y, x
end

# (label, family, fitter(Y, M), post-fit call returning (getLV, link prediction, fitted))
function _ckm_cases(binom::Bool)
    Y, x = _ckm_data(binom)
    fam = binom ? Binomial() : Poisson()
    Nk = binom ? (; N = fill(30, _CKM_P, _CKM_N)) : (;)
    xenv = x[1, :, :]                      # n×1
    TR = reshape([0.5, -1.0, 0.2, 1.1, -0.3], _CKM_P, 1)
    it = (; iterations = 40)
    return Y, [
        ("GllvmCovFit", (Yf, M) -> fit_gllvm_cov(Yf; family = fam, X = x, K = 1, mask = M, Nk..., it...),
            (f, Yq, kw) -> (getLV(f, Yq, x; Nk..., kw...), predict(f, Yq, x; type = :link, Nk..., kw...), fitted(f, Yq, x; Nk..., kw...))),
        ("RowEffectFit", (Yf, M) -> fit_roweffect_gllvm(Yf; family = fam, K = 1, mask = M, Nk..., it...),
            (f, Yq, kw) -> (getLV(f, Yq; Nk..., kw...), predict(f, Yq; type = :link, Nk..., kw...), nothing)),
        ("GllvmSpeciesCovFit", (Yf, M) -> fit_gllvm_speciescov(Yf; family = fam, X = x, K = 1, mask = M, Nk..., it...),
            (f, Yq, kw) -> (getLV(f, Yq, x; Nk..., kw...), predict(f, Yq, x; type = :link, Nk..., kw...), fitted(f, Yq, x; Nk..., kw...))),
        ("FourthCornerFit", (Yf, M) -> fit_fourthcorner_gllvm(Yf; family = fam, Xenv = xenv, TR = TR, K = 1, mask = M, Nk..., it...),
            (f, Yq, kw) -> (getLV(f, Yq, xenv, TR; Nk..., kw...), predict(f, Yq, xenv, TR; type = :link, Nk..., kw...), fitted(f, Yq, xenv, TR; Nk..., kw...))),
    ]
end

_ckm_maxdiff(a, b) = maximum(abs.(a .- b))

@testset "covariate-kernel post-fit mask (Q-F21-7 / Q-F12-D5)" begin
    M = _ckm_mask()
    @test count(!, M) == 30
    for binom in (false, true)
        Y0, cases = _ckm_cases(binom)
        Y0 = copy(Y0)
        # Only the masked placeholders change. A Binomial one stays inside 0:30, because the
        # call without a mask refuses a count above the trials.
        Y1 = copy(Y0); Y1[.!M] .= binom ? mod.(Y0[.!M] .+ 15, 31) : Y0[.!M] .+ 25
        Ym = Matrix{Union{Missing, Int}}(Y0); Ym[.!M] .= missing
        for (label, fitter, call) in cases
            @testset "$label, $(binom ? "Binomial" : "Poisson")" begin
                fit = fitter(Y0, M)

                G0, P0, F0 = call(fit, Y0, (; mask = M))
                G1, P1, F1 = call(fit, Y1, (; mask = M))
                # the placeholder moves nothing when the mask is given
                @test _ckm_maxdiff(G1, G0) < 1e-12
                @test _ckm_maxdiff(P1, P0) < 1e-12
                F0 === nothing || @test _ckm_maxdiff(F1, F0) < 1e-12

                # ... and it does move the answer without the mask (the old behaviour)
                Gn0, Pn0, _ = call(fit, Y0, (;))
                Gn1, Pn1, _ = call(fit, Y1, (;))
                @info "$label $(binom ? "Binomial" : "Poisson"): placeholder shifted by $(binom ? 15 : 25), no mask" max_dLV = _ckm_maxdiff(Gn1, Gn0) max_dlink = _ckm_maxdiff(Pn1, Pn0)
                @test _ckm_maxdiff(Gn1, Gn0) > 1e-3
                @test _ckm_maxdiff(Pn1, Pn0) > 1e-3

                # `missing` in Y with no mask equals the mask call; both together agree too
                Gm, Pm, Fm = call(fit, Ym, (;))
                @test _ckm_maxdiff(Gm, G0) < 1e-12
                @test _ckm_maxdiff(Pm, P0) < 1e-12
                F0 === nothing || @test _ckm_maxdiff(Fm, F0) < 1e-12
                Gb, Pb, _ = call(fit, Ym, (; mask = M))
                @test _ckm_maxdiff(Gb, G0) < 1e-12 && _ckm_maxdiff(Pb, P0) < 1e-12

                # a complete Y with an all-true mask is the complete-Y call
                Gt, Pt, _ = call(fit, Y0, (; mask = trues(size(Y0))))
                @test Gt == Gn0 && Pt == Pn0

                # a mask of the wrong shape is a named error
                @test_throws DimensionMismatch call(fit, Y0, (; mask = M[1:end-1, :]))
            end
        end
    end
end
