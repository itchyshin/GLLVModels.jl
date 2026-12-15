using GLLVModels, Test, Random, Distributions

@testset "Two-part substrate (Delta-lognormal)" begin
    @testset "Λ = 0 reduces to independent two-part loglik (exact)" begin
        Random.seed!(130)
        p, K, n = 6, 2, 50
        βz = 0.4 .* randn(p)                      # occurrence logits
        βc = 0.5 .* randn(p)                      # positive meanlog
        σ = 0.7
        π = inv.(1 .+ exp.(-βz))
        Y = zeros(p, n)
        for t in 1:p, s in 1:n
            if rand() < π[t]
                Y[t, s] = exp(βc[t] + σ * randn())
            end                                    # else stays 0 (absence)
        end

        ll = GLLVModels.delta_lognormal_marginal_loglik_laplace(Y, zeros(p, K), βz, βc, σ)
        ref = 0.0
        for t in 1:p, s in 1:n
            ref += Y[t, s] > 0 ? (log(π[t]) + logpdf(LogNormal(βc[t], σ), Y[t, s])) :
                                 log(1 - π[t])
        end
        @test ll ≈ ref atol = 1e-8
    end

    @testset "K = 1 single site ≈ quadrature (Laplace exact for Δ-lognormal)" begin
        Random.seed!(131)
        p, K = 6, 1
        βz = 0.3 .* randn(p)
        βc = 0.5 .* randn(p)
        σ = 0.6
        Λc = reshape(0.4 .* randn(p), p, 1)
        ztrue = randn()
        π = inv.(1 .+ exp.(-βz))
        y = zeros(p)
        for t in 1:p
            if rand() < π[t]
                y[t] = exp(βc[t] + Λc[t, 1] * ztrue + σ * randn())
            end
        end
        Y = reshape(y, p, 1)
        ll_lap = GLLVModels.delta_lognormal_marginal_loglik_laplace(Y, Λc, βz, βc, σ)

        zs = range(-10, 10; length = 8001); dz = step(zs)
        marg = 0.0
        for z in zs
            lp = 0.0
            for t in 1:p
                πt = inv(1 + exp(-βz[t]))
                lp += y[t] > 0 ? (log(πt) + logpdf(LogNormal(βc[t] + Λc[t, 1] * z, σ), y[t])) :
                                 log(1 - πt)
            end
            marg += exp(lp) * pdf(Normal(), z) * dz
        end
        ll_quad = log(marg)
        # the positive part is Gaussian in log y ⇒ the Laplace is exact; only
        # quadrature grid error separates them.
        @test ll_lap ≈ ll_quad atol = 1e-3
    end
end

# log(1 − π) at a large occurrence predictor. Every two-part kernel formed it as
# `log1p(-π)` with π = logistic(η^z), whose error is about eps·e^{η^z}: 1e-7 at 20 and
# 2e-3 at the η clamp. The site log-posterior was then too noisy for the mode search's
# `q1 >= q0` step check, and the site's Laplace value was -Inf where gllvmTMB's
# `delta_gamma()` objective is finite.
@testset "two-part kernels: log(1 − π) at a large occurrence predictor" begin
    G = GLLVModels
    ref(η) = Float64(-log1p(exp(big(η))))            # log(1 − logistic(η)), 256-bit
    # (family, y that takes the log(1 − π) branch): absence for the hurdle and delta
    # families, a positive count for the zero-inflated mixtures.
    cases = [(G.DeltaLogNormal(0.7), 0.0), (G.DeltaGamma(2.0), 0.0), (G.HurdlePoisson(), 0),
             (G.HurdleNB(3.0), 0), (G.BetaHurdle(5.0), 0.0), (G.ZIPoisson(), 2),
             (G.ZINB(3.0), 2), (G.ZIB(6), 2)]
    for (fam, y) in cases, ηc in (-0.5, 1.2)
        base = G._tp_pieces(fam, y, 0.0, ηc)[5] - ref(0.0)   # the part that does not depend on η^z
        for ηz in (-30.0, -8.0, -0.3, 0.3, 5.0, 8.0, 8.5, 12.0, 16.0, 20.0, 25.0, 28.0, 30.0)
            @test G._tp_pieces(fam, y, ηz, ηc)[5] - base ≈ ref(ηz) atol = 1e-12 rtol = 4eps()
        end
    end
    # Up to η^z = 8 the old expression is kept, so those values are bit-identical.
    for ηz in (-30.0, -3.0, -1e-9, 0.0, 0.3, 5.0, 8.0)
        π = inv(1 + exp(-ηz))
        @test G._tp_log1m_logistic(ηz, π) === log1p(-π)
    end
    # The site that showed it (shared-predictor delta-Gamma, a point gllvmTMB evaluates to a
    # finite objective): the Newton stage stopped 4e-6 from the mode because one absence
    # cell at η = 20.09 carried 9e-8 of noise, more than a step could gain.
    β = [-8.476834509336198, -0.12781531754476114, 0.3760183725955887, -0.7121860534149331]
    α = [4.981241567909705, 1.2602480801872835, 4.829404863132326, 4.085116990721784]
    Λ = [0.5868284195782149 0.0; 1.3481992205235467 0.7958030894630418;
         -0.2976363224839248 0.18447111045515813; 0.681625101015898 0.9804139898837284]
    y = [2.157445915685391, 0.0, 0.9435095926192405, 0.0]
    fams = G.DeltaGamma.(α)
    ẑ, ok = G._twopart_mode_search(fams, y, Λ, Λ, β, β)
    @test ok
    @test ẑ ≈ [11.92621809701381, 5.198082434585065] atol = 1e-7   # exact-Hessian Newton, ForwardDiff
    @test isfinite(G.twopart_loglik_site(fams, y, Λ, Λ, β, β))
    Y = reshape(y, 4, 1)
    @test isfinite(G.delta_gamma_marginal_loglik_laplace(Y, Λ, β, β, α; Λz = Λ))
end
