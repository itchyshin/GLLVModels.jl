using GLLVModels, Test, Random, Distributions, DelimitedFiles, ForwardDiff, LinearAlgebra

# Zero-truncated NB1 (`TruncatedNegBin1`), refs #1649, scorecard row fam_truncated_nbinom1.
#
# gllvmTMB exports `truncated_nbinom1()` but its fitter refuses it ("Unsupported
# family"), so there is no fitted R twin. The R side of this test is the
# distribution written as gllvmTMB writes its pieces (see the header of
# test/fixtures/truncated_nbinom1/gen_truncated_nbinom1_fixture.R): density grid,
# P(Y = 0), the constructor's `linkinv` mean, and an R maximum-likelihood fit of the
# independent shared-phi model. The generating script and its outputs are committed.
#
# Comparator: |a - b| <= 1e-6 + 1e-4 * max(|a|, |b|).

const _G = GLLVModels
const _FX = joinpath(@__DIR__, "..", "fixtures", "truncated_nbinom1")
_close(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

_csv(name) = readdlm(joinpath(_FX, name), ',', skipstart = 1)

@testset "truncated NB1: density, P(0) and mean vs the R reference" begin
    g = _csv("density_grid.csv")
    @test size(g, 1) == 144
    bad = Int[]
    for i in axes(g, 1)
        μ, φ, y = g[i, 1], g[i, 2], Int(g[i, 3])
        f = TruncatedNegBin1(φ)
        ok = _close(_G._glm_logpdf(f, μ, 1, y), g[i, 4]) &&
             _close(-_G._truncnb1_a(μ, φ), g[i, 5]) &&
             _close(_G._truncnb1_mean(μ, φ), g[i, 6])
        ok || push!(bad, i)
    end
    @test isempty(bad)
end

@testset "truncated NB1: pmf is a proper distribution on y >= 1" begin
    for (μ, φ) in ((0.3, 0.5), (2.5, 0.5), (8.0, 2.0), (30.0, 0.05))
        f = TruncatedNegBin1(φ)
        w = [exp(_G._glm_logpdf(f, μ, 1, y)) for y in 1:6000]
        @test sum(w) ≈ 1 atol = 1e-10
        @test sum(w .* (1:6000)) ≈ _G._truncnb1_mean(μ, φ) rtol = 1e-9
    end
    @test _G._glm_logpdf(TruncatedNegBin1(0.5), 2.0, 1, 0) == -Inf
end

@testset "truncated NB1: score, observed and Fisher weights against AD" begin
    for (μ, φ) in ((0.2, 0.3), (2.0, 0.5), (8.0, 2.0), (30.0, 0.05))
        f = TruncatedNegBin1(φ)
        η = log(μ)
        ℓ(e, y) = _G._glm_logpdf(f, exp(e), 1, y)
        sc(y) = ForwardDiff.derivative(e -> ℓ(e, y), η)
        ob(y) = -ForwardDiff.derivative(e -> ForwardDiff.derivative(e2 -> ℓ(e2, y), e), η)
        for y in (1, 2, 5, 12)
            @test _close(_G._glm_score(f, μ, 1, μ, y), sc(y))
            @test _close(_G._glm_obs_weight(f, μ, 1, μ, y, _G.LogLink(), η), ob(y))
        end
        pm = [exp(_G._glm_logpdf(f, μ, 1, y)) for y in 1:4000]
        @test abs(sum(pm .* sc.(1:4000))) < 1e-8
        # Fisher weight = Var(score) under the truncated pmf (the NB1 sum is truncated at
        # 1 - 1e-12 of its mass, so the agreement is ~1e-8, not machine precision).
        @test _G._glm_weight(f, μ, 1, μ) ≈ sum(pm .* sc.(1:4000) .^ 2) rtol = 1e-6
    end
end

function _tnb1_data()
    long = _csv("data_Y.csv")
    p = Int(maximum(long[:, 1])); n = Int(maximum(long[:, 2]))
    Y = zeros(Int, p, n)
    for r in eachrow(long)
        Y[Int(r[1]), Int(r[2])] = Int(r[3])
    end
    return Y
end

@testset "truncated NB1: Laplace at Λ = 0 and the shared-phi fit vs R maximum likelihood" begin
    Y = _tnb1_data()
    p, n = size(Y)
    mle = _csv("mle.csv")
    est = Float64.(mle[:, 2])
    se_r = Float64.(mle[:, 3])
    summ = _csv("mle_summary.csv")
    ll_r = Float64(summ[1, 1])

    # Same integration rule: with Λ = 0 the Laplace marginal is the exact independent loglik.
    ll0 = truncated_nbinom1_marginal_loglik_laplace(Y, zeros(p, 0), est[1:p], exp(est[p + 1]))
    @test _close(ll0, ll_r)
    ll_cell = sum(_G._glm_logpdf(TruncatedNegBin1(exp(est[p + 1])), exp(est[t]), 1, Y[t, i])
                  for t in 1:p, i in 1:n)
    @test _close(ll_cell, ll_r)

    fit = fit_truncated_nbinom1_gllvm(Y; K = 0)
    @test fit isa TruncatedNegBin1Fit
    @test fit.converged
    @test _close(fit.loglik, ll_r)
    for t in 1:p
        @test _close(fit.β[t], est[t])
    end
    @test _close(log(fit.φ), est[p + 1])

    # Standard errors on the log scale: central-difference Hessian of the Julia objective.
    negll(θ) = -truncated_nbinom1_marginal_loglik_laplace(Y, zeros(p, 0), θ[1:p], exp(θ[p + 1]))
    θ̂ = vcat(est[1:p], est[p + 1])
    h = 1e-3
    H = zeros(p + 1, p + 1)
    for i in 1:(p + 1), j in 1:(p + 1)
        ei = zeros(p + 1); ei[i] = h
        ej = zeros(p + 1); ej[j] = h
        H[i, j] = (negll(θ̂ + ei + ej) - negll(θ̂ + ei - ej) -
                   negll(θ̂ - ei + ej) + negll(θ̂ - ei - ej)) / (4h^2)
    end
    se_j = sqrt.(diag(inv(Symmetric(H))))
    for k in 1:(p + 1)
        @test _close(se_j[k], se_r[k])
    end
end

@testset "truncated NB1: fit_gllvm route, K = 1 fit, input guards" begin
    Y = _tnb1_data()
    f1 = fit_truncated_nbinom1_gllvm(Y; K = 1)
    f0 = fit_truncated_nbinom1_gllvm(Y; K = 0)
    @test f1.converged
    @test f1.loglik > f0.loglik
    @test size(f1.Λ) == (5, 1)
    fg = fit_gllvm(Y; family = TruncatedNegBin1(), K = 1)
    @test fg isa TruncatedNegBin1Fit
    @test _close(fg.loglik, f1.loglik)
    @test_throws ArgumentError fit_truncated_nbinom1_gllvm(Y .- 1; K = 1)
    @test_throws ArgumentError fit_truncated_nbinom1_gllvm(Y; K = 1, link = _G.IdentityLink())
    @test_throws ArgumentError fit_truncated_nbinom1_gllvm(Y; K = 1, hessian = :nope)
    Ym = Matrix{Union{Missing,Int}}(Y); Ym[1, 1] = missing
    @test fit_truncated_nbinom1_gllvm(Ym; K = 1).converged
end

# ADEMP recovery (AGENTS.md design rule 1). Aim: recover the shared phi and the
# intercepts of a K = 1 truncated NB1 GLLVM. Data: p = 6, n = 120, phi = 0.6, 8 draws.
# Method: fit_truncated_nbinom1_gllvm(K = 1). Performance: median relative phi error and
# mean intercept bias, with bounds fixed before the run (25% and 0.15).
@testset "truncated NB1: ADEMP recovery of phi and intercepts" begin
    p, n, φ0 = 6, 120, 0.6
    β0 = [0.5, 1.0, 1.4, 0.8, 1.2, 0.7]
    λ0 = [0.5, -0.4, 0.3, 0.6, -0.2, 0.4]
    function draw(rng)
        z = randn(rng, n)
        Y = zeros(Int, p, n)
        for t in 1:p, i in 1:n
            μ = exp(β0[t] + λ0[t] * z[i])
            d = NegativeBinomial(μ / φ0, 1 / (1 + φ0))
            y = 0
            while y < 1
                y = rand(rng, d)
            end
            Y[t, i] = y
        end
        return Y
    end
    rng = MersenneTwister(1205)
    φs = Float64[]; bs = Vector{Float64}[]; conv = Bool[]
    for _ in 1:8
        f = fit_truncated_nbinom1_gllvm(draw(rng); K = 1)
        push!(φs, f.φ); push!(bs, f.β .- β0); push!(conv, f.converged)
    end
    @test count(conv) >= 7
    @test sort(abs.(φs ./ φ0 .- 1))[4] < 0.25
    @test abs(mean(mean.(bs))) < 0.15
end
