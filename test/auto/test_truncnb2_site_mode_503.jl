# Zero-truncated NB2, per-trait r: the site mode search must end at the mode (refs #503).
#
# On some sites the Fisher-scoring search used all its steps far from the mode and the site
# returned a finite, wrong value. Such a site is now continued with damped Newton steps.

using GLLVModels, Test, Random, Distributions, LinearAlgebra, StableRNGs, Optim, ForwardDiff

@testset "truncated NB2 per-trait site mode (#503)" begin
    rng = StableRNG(503)
    link = LogLink()
    positive(μ) = (x = 0; while x == 0
        x = rand(rng, NegativeBinomial(1.0, 1 / (1 + max(μ, 0.05))))
    end; x)
    worst, off, checked = 0.0, 0.0, 0
    for _ in 1:600
        p, K = rand(rng, 4:12), rand(rng, 1:3)
        sc = rand(rng, (0.5, 1.0, 2.0, 3.0))
        Λ = sc .* randn(rng, p, K)
        β = randn(rng, p)
        zt = randn(rng, K)
        y = [positive(exp(clamp(β[t] + dot(Λ[t, :], zt), -5, 6))) for t in 1:p]
        Λe = Λ .* (1 .+ 0.5 .* randn(rng, p, K))
        fams = GLLVModels.TruncatedNegBin2.(fill(1.0, p))
        # An independent optimiser of the same log posterior.
        q(z) = GLLVModels._grouped_laplace_mode_logpost(fams, y, ones(Int, p), Λe, β, link, z)
        r = Optim.optimize(z -> -q(z), zeros(K), Optim.Newton(),
                           Optim.Options(g_tol = 1e-9); autodiff = :forward)
        zr = Optim.minimizer(r)
        maximum(abs, ForwardDiff.gradient(q, zr)) < 1e-7 || continue
        maximum(abs, β .+ Λe * zr) < 30 || continue    # the kernel clamps η at ±30
        checked += 1
        μ = exp.(β .+ Λe * zr)
        W = GLLVModels._truncnb2_observed_weight.(fams, μ, y, Ref(link))
        A = Symmetric(Λe' * (W .* Λe) + I)
        isposdef(A) || continue
        reference = sum(GLLVModels._glm_logpdf(fams[t], μ[t], 1, y[t]) for t in 1:p) -
            0.5 * dot(zr, zr) - 0.5 * logdet(A)
        value = GLLVModels.truncated_nbinom2_pertrait_marginal_loglik_laplace(
            reshape(y, p, 1), Λe, β, fill(1.0, p))
        off = max(off, abs(value - reference))
    end
    @test checked > 500
    @test off < 1e-4
end
