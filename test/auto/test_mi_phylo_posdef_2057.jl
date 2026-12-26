using Test, GLLVModels, LinearAlgebra, Random

# Issue #2057: fit_gaussian_mi_phylo(Y, x, A; K = 1) threw a raw PosDefException inside
# _mi_phylo_nll during the ForwardDiff line search on an ill-conditioned phylogenetic
# correlation matrix (cond(A) ~ 1e5, eigmin ~ 1e-4). Causes: _mi_phylo_precompute formed
# inv(Aoo) and Acond = Amm - Amo inv(Aoo) Aom, which loses positive semi-definiteness in
# floating point, and the NLL factorised with cholesky(...) unguarded. Fixes: Cholesky
# solves + symmetrised, eigenvalue-clamped Acond; non-PD trial points return +Inf.

# 30-species correlation matrix with a geometric spectrum 1e-4 .. 10 (cond ~ 1e5).
function _p2057_ill_A(p::Int; seed::Int = 2057)
    rng = MersenneTwister(seed)
    Q = Matrix(qr(randn(rng, p, p)).Q)
    λ = 10 .^ range(-4, 1, length = p)
    M = Symmetric(Q * Diagonal(λ) * Q')
    d = 1 ./ sqrt.(diag(M))
    return Matrix(Symmetric(d .* Matrix(M) .* d'))
end

# y[t,s] = a + b x_t + λ_t η_s + ε_ts with x ~ N(α 1, σx² A).
function _p2057_data(A, p::Int, n::Int, miss_idx; seed::Int = 11)
    rng = MersenneTwister(seed)
    E = eigen(Symmetric(A))
    xfull = 0.5 .+ 1.2 .* (E.vectors * (sqrt.(max.(E.values, 0)) .* randn(rng, p)))
    Λtrue = 0.8 .* randn(rng, p, 1)
    y = 1.0 .+ 0.7 .* xfull .+ Λtrue * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    x = Vector{Union{Missing, Float64}}(xfull)
    x[miss_idx] .= missing
    return y, x, xfull
end

@testset "mi_phylo: ill-conditioned A does not throw PosDefException (#2057)" begin
    G = GLLVModels
    p, n = 30, 40
    A = _p2057_ill_A(p)
    ev = eigvals(Symmetric(A))
    @test ev[1] < 1e-2
    @test 1e3 < cond(A) < 1e8
    mis = [3, 7, 12, 18, 25, 29]
    y, x, _ = _p2057_data(A, p, n, mis)
    obs = setdiff(1:p, mis)

    @testset "precompute: Acond symmetric and positive semi-definite" begin
        pc = G._mi_phylo_precompute(A, obs, mis)
        @test issymmetric(pc.Acond)
        @test minimum(eigvals(Symmetric(pc.Acond))) >= 0
        @test all(isfinite, pc.Acond)
        @test all(isfinite, pc.Creg)
        @test isfinite(pc.logdetAoo)
        # Creg = Amo Aoo^-1 still solves the regression of the missing on the observed
        @test pc.Creg * A[obs, obs] ≈ A[mis, obs] rtol = 1e-6 atol = 1e-8
    end

    @testset "fit succeeds with finite logLik and EBLUPs" begin
        fit = G.fit_gaussian_mi_phylo(y, x, A; K = 1)
        @test isfinite(fit.logLik)
        @test isfinite(fit.b_x) && isfinite(fit.a) && isfinite(fit.α)
        @test fit.σ_x > 0 && fit.σ_eps > 0
        @test all(isfinite, fit.Λ)
        @test length(fit.eblup_x) == p
        @test all(isfinite, fit.eblup_x)
        @test fit.eblup_x[obs] == Float64.(x[obs])
        @test fit.n_missing == length(mis)
    end

    @testset "nugget = true fit succeeds too" begin
        fit = G.fit_gaussian_mi_phylo(y, x, A; K = 1, nugget = true)
        @test isfinite(fit.logLik)
        @test all(isfinite, fit.eblup_x)
        @test fit.sd_x > 0 && fit.sigma_mi > 0
    end
end

@testset "mi_phylo: non-PD trial points return +Inf, not an exception (#2057)" begin
    G = GLLVModels
    p, n, K = 8, 10, 1
    A = [0.6^abs(i - j) for i in 1:p, j in 1:p]
    mis = [2, 5]
    obs = setdiff(1:p, mis)
    y, x, _ = _p2057_data(A, p, n, mis; seed = 5)
    xo = Float64[x[i] for i in obs]
    pc = G._mi_phylo_precompute(A, obs, mis)
    θ = vcat(0.0, 1.0, 0.0, 0.0, 0.0, fill(0.3, p * K))
    @test isfinite(G._mi_phylo_nll(θ, y, xo, obs, mis, pc, p, n, K))

    # A deliberately indefinite conditional covariance makes Σ_R + n B non-PD.
    pc_bad = merge(pc, (Acond = -1e3 .* Matrix{Float64}(I, length(mis), length(mis)),))
    @test G._mi_phylo_nll(θ, y, xo, obs, mis, pc_bad, p, n, K) == Inf

    # nugget NLL: a non-PD observed block of V (negative variance scale cannot occur, so
    # use an indefinite A) returns +Inf too
    A_bad = Matrix{Float64}(I, p, p); A_bad[1, 2] = A_bad[2, 1] = 50.0
    θn = vcat(0.0, 1.0, 0.0, 0.0, 0.0, fill(0.3, p * K), -3.0)
    @test G._mi_phylo_nugget_nll(θn, y, xo, obs, mis, A_bad, p, n, K) == Inf
end

@testset "mi_phylo: well-conditioned fits are unchanged (#2057)" begin
    G = GLLVModels
    p, n = 12, 30
    A = [0.5^abs(i - j) for i in 1:p, j in 1:p]
    mis = [3, 8]
    obs = setdiff(1:p, mis)
    y, x, _ = _p2057_data(A, p, n, mis; seed = 3)
    xo = Float64[x[i] for i in obs]

    # precompute agrees with the former inv()-based formulas
    pc = G._mi_phylo_precompute(A, obs, mis)
    AooInv_old = inv(A[obs, obs])
    Creg_old = A[mis, obs] * AooInv_old
    Acond_old = Matrix(Symmetric(A[mis, mis] - Creg_old * A[obs, mis]))
    @test pc.AooInv ≈ AooInv_old rtol = 1e-10
    @test pc.Creg ≈ Creg_old rtol = 1e-10
    @test pc.Acond ≈ Acond_old rtol = 1e-10
    @test pc.logdetAoo ≈ logdet(A[obs, obs]) rtol = 1e-12

    # the NLL at a fixed point is the same as with the old pieces
    pc_old = (AooInv = AooInv_old, logdetAoo = logdet(A[obs, obs]), Creg = Creg_old,
              Acond = Acond_old)
    θ = vcat(1.0, 0.7, 0.5, 0.1, -0.5, 0.4 .* ones(p))
    @test G._mi_phylo_nll(θ, y, xo, obs, mis, pc, p, n, 1) ≈
          G._mi_phylo_nll(θ, y, xo, obs, mis, pc_old, p, n, 1) rtol = 1e-10

    # the EBLUP rewrite equals the former (Vmo⁻¹ + H)⁻¹ (Vmo⁻¹ m + g)
    Vmo = 1.3^2 .* pc.Acond
    m_mo = 0.5 .+ pc.Creg * (xo .- 0.5)
    Σ_R = 0.4^2 .* ones(p, p) + 0.25 * I
    Σ_Rinv = inv(Symmetric(Σ_R))
    Su = vec(sum(y .- 0.3, dims = 2))
    b_x = 0.7
    prec = inv(Vmo) + n * b_x^2 .* Σ_Rinv[mis, mis]
    rhs = (Vmo \ m_mo) .+ b_x .* (Σ_Rinv * Su)[mis]
    @test G._mi_phylo_eblup_missing(Vmo, m_mo, Σ_Rinv, Su, mis, n, b_x) ≈ prec \ rhs rtol = 1e-8

    fit = G.fit_gaussian_mi_phylo(y, x, A; K = 1)
    @test isfinite(fit.logLik)
    @test all(isfinite, fit.eblup_x)
    @test fit.eblup_x[obs] == xo
    @test fit.n_missing == 2
end
