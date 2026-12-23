using GLLVModels, Test, LinearAlgebra, Random, Statistics, Distributions, ForwardDiff

# Track T3: multiple missing predictors, jointly integrated (mi() vector axis).
#
# Generalises the augmented-(z, x) Laplace from ONE site-level continuous
# predictor x_s to a VECTOR x_s ∈ R^q, each coordinate possibly missing per site,
# integrated JOINTLY:
#   y[t,s] ~ family(link⁻¹(η[t,s])),  η[t,s] = β_t + (b·x_s) + (Λ z_s)_t,
#   x_s ~ N(μ, Σ_x),  Σ_x a q×q covariance (packed as a Cholesky factor).
# Per site, the OBSERVED coordinates of x_s are conditioned on (folded into the
# offset, contributing their N(x_o; μ_o, Σ_oo) density); the MISSING subset is
# integrated jointly with z_s via a (K + #missing) bordered Laplace. The
# predictor-side prior on the missing block is the conditional precision of
# x_m | x_o under N(μ, Σ_x).
#
# Verification gates (must all pass before the slice is "done"):
#   1. q=1 reduction: equals the existing single-predictor path to ≈1e-8.
#   2. Gaussian equality: family=Normal multi-predictor = brute-force Gaussian FIML
#      (≈1e-6); cross-check vs missing_predictor_fiml when q=1.
#   3. AD-vs-FD ≤ 1e-6 on the packed multi-predictor objective (incl. Σ_x Cholesky).
#   4. Quadrature: q=2 with both missing ≈ (K+2)-dim Gauss–Hermite (Laplace tol).
#   5. Recovery: q=2 correlated predictors partially missing under MAR — b is
#      recovered near truth and beats complete-case; identifiability holds.
#   6. Regression: existing single-predictor suites still pass (separate files).

# Helpers for the packed Σ_x Cholesky parametrisation used by the test oracles.
# θ_chol = [L11, L21, L22, L31, L32, L33, ...] (lower-tri, log-diagonal), the same
# convention as GLLVModels._mi_unpack_cholesky.
function chol_from_packed(c, q)
    L = zeros(eltype(c), q, q)
    k = 1
    for j in 1:q, i in j:q
        L[i, j] = i == j ? exp(c[k]) : c[k]
        k += 1
    end
    return L
end
packed_from_chol(L) = begin
    q = size(L, 1)
    out = Float64[]
    for j in 1:q, i in j:q
        push!(out, i == j ? log(L[i, j]) : L[i, j])
    end
    out
end

@testset "multi missing predictor (mi() vector axis)" begin

    # --- Gate 1: q=1 reduction to the single-predictor path -----------------
    @testset "q=1 reduces to single-predictor marginal (≈1e-8)" begin
        Random.seed!(401)
        p, n, K = 5, 40, 1
        β = randn(p) .* 0.3
        Λ = reshape([0.5, 0.4, -0.3, 0.35, 0.2], p, K)
        b_x, μ_x, σ_x = 0.6, 0.5, 0.8
        x = μ_x .+ σ_x .* randn(n)
        η = β .+ b_x .* x' .+ Λ * randn(K, n)
        Y = [rand(Poisson(exp(η[t, s]))) for t in 1:p, s in 1:n]
        N = ones(Int, p, n)
        xm = Vector{Union{Missing,Float64}}(x)
        xm[[3, 11, 25, 38]] .= missing

        # single-predictor reference
        ll1 = GLLVModels.marginal_loglik_laplace_xs(Poisson(), Y, N, Λ, β, LogLink();
                                               x = xm, b_x = b_x, μ_x = μ_x, σ_x2 = σ_x^2)
        # multi-predictor with q=1: X is n×1, b/μ length-1, Σ_x 1×1.
        X = reshape(Vector{Union{Missing,Float64}}(xm), n, 1)
        L = reshape([σ_x], 1, 1)                      # Σ_x = σ_x²
        llq = GLLVModels.marginal_loglik_laplace_mi(Poisson(), Y, N, Λ, β, LogLink();
                                               X = X, b = [b_x], μ = [μ_x], Lx = L)
        @test llq ≈ ll1 atol = 1e-8
    end

    # --- Gate 2: Gaussian equality vs brute-force FIML ----------------------
    @testset "Gaussian multi-predictor = brute-force Gaussian FIML (≈1e-6)" begin
        Random.seed!(402)
        p, n, K, q = 4, 30, 1, 2
        a = [0.4, -0.2, 0.1, 0.3]
        Λ = reshape([0.6, 0.5, -0.4, 0.3], p, K)
        b = [0.8, -0.5]
        μ = [0.3, -0.1]
        Σx = [0.6 0.2; 0.2 0.5]
        σ_eps = 0.4
        Lx = cholesky(Σx).L
        Xfull = (μ' .+ randn(n, q) * Lx')           # n×q
        η = randn(K, n)
        y = a .+ (Xfull * b)' .+ Λ * η .+ σ_eps .* randn(p, n)
        X = Matrix{Union{Missing,Float64}}(Xfull)
        miss = [(2, 1), (7, 2), (15, 1), (15, 2), (22, 2)]
        for (s, j) in miss
            X[s, j] = missing
        end

        # Multi-predictor Gaussian marginal (identity link). Σ_eps carried as a
        # log-σ scalar tacked onto the family marker via the Normal path.
        llmi = GLLVModels.marginal_loglik_mi_gaussian(y, X, a, Λ, b, μ, Lx, σ_eps^2)

        # Brute-force Gaussian FIML over observed cells. Stack w = [y (p); x (q)]:
        #   y = a + B x + Λη + ε,  x ~ N(μ, Σx),  (Bx)_t = b·x.
        # ⇒ joint w ~ N(mw, V) with mw = [a + b·μ ; μ] and
        #   Vyy = ΛΛ' + σ²I + (b'Σx b) 11',  Vyx = 1_p (Σx b)',  Vxx = Σx.
        # Per site, keep all of y plus the OBSERVED coords of x; the observed-block
        # marginal Gaussian density integrates out the missing coords exactly.
        mw = vcat(a .+ (b ⋅ μ), μ)
        Vyy = Λ * Λ' + σ_eps^2 * I + (transpose(b) * Σx * b) .* (ones(p) * ones(p)')
        Vyx = ones(p) * (Σx * b)'
        V = [Vyy Vyx; Vyx' Σx]
        function site_ll(s)
            ys = y[:, s]
            xs = X[s, :]
            obsj = findall(j -> !ismissing(xs[j]), 1:q)
            oidx = vcat(1:p, p .+ obsj)
            mo = vcat(ys, Float64[xs[j] for j in obsj])
            Vo = V[oidx, oidx]
            r = mo .- mw[oidx]
            return -0.5 * (length(oidx) * log(2π) + logdet(Vo) + r' * (Vo \ r))
        end
        ll_bf = sum(site_ll(s) for s in 1:n)
        @test llmi ≈ ll_bf atol = 1e-6
    end

    # --- Gate 3: AD-vs-FD on the packed multi-predictor objective ----------
    @testset "packed multi-predictor marginal is AD-clean (≤1e-6)" begin
        Random.seed!(403)
        p, n, K, q = 5, 50, 1, 2
        β0 = randn(p) .* 0.3
        Λ0 = reshape([0.5, 0.4, -0.3, 0.35, 0.2], p, K)
        b0 = [0.5, -0.4]
        μ0 = [0.3, -0.2]
        Σx = [0.5 0.15; 0.15 0.4]
        Lx0 = cholesky(Σx).L
        Xfull = (μ0' .+ randn(n, q) * Lx0')
        η = β0 .+ (Xfull * b0)' .+ Λ0 * randn(K, n)
        Y = [rand(Poisson(exp(η[t, s]))) for t in 1:p, s in 1:n]
        N = ones(Int, p, n)
        X = Matrix{Union{Missing,Float64}}(Xfull)
        for (s, j) in [(3, 1), (11, 2), (25, 1), (25, 2), (40, 2)]
            X[s, j] = missing
        end
        cpack0 = packed_from_chol(Lx0)
        # θ = [β (p); vec(Λ) (pK); b (q); μ (q); chol-packed (q(q+1)/2)]
        nchol = q * (q + 1) ÷ 2
        function f(θ)
            β = θ[1:p]
            Λ = reshape(θ[(p + 1):(p + p * K)], p, K)
            o = p + p * K
            b = θ[(o + 1):(o + q)]
            μ = θ[(o + q + 1):(o + 2q)]
            cpack = θ[(o + 2q + 1):(o + 2q + nchol)]
            L = chol_from_packed(cpack, q)
            GLLVModels.marginal_loglik_laplace_mi(Poisson(), Y, N, Λ, β, LogLink();
                                             X = X, b = b, μ = μ, Lx = L)
        end
        θ = vcat(β0, vec(Λ0), b0, μ0, cpack0)
        g_ad = ForwardDiff.gradient(f, θ)
        h = 1e-6
        g_fd = similar(θ)
        for i in eachindex(θ)
            θp = copy(θ); θm = copy(θ)
            θp[i] += h; θm[i] -= h
            g_fd[i] = (f(θp) - f(θm)) / (2h)
        end
        @test maximum(abs, g_ad .- g_fd) < 1e-6
    end

    # --- Gate 4: quadrature for q=2, one site both missing ------------------
    @testset "missing-site marginal (q=2 both missing) ≈ (K+2)-dim quadrature" begin
        Random.seed!(404)
        p, K, q = 5, 1, 2
        β = randn(p) .* 0.3
        Λ = reshape([0.5, 0.4, -0.3, 0.35, 0.2], p, K)
        b = [0.6, -0.4]
        μ = [0.4, -0.1]
        Σx = [0.5 0.2; 0.2 0.45]
        Lx = cholesky(Σx).L
        y = rand(Poisson(2.0), p)
        N = ones(Int, p)
        xmiss = [missing, missing]
        ll_lap = GLLVModels.laplace_loglik_site_mi(Poisson(), y, N, Λ, β, LogLink();
                                              x = xmiss, b = b, μ = μ, Lx = Lx)
        # 3-D Gauss–Hermite over (z, x1, x2): factor N(x; μ, Σx) via x = μ + Lx u,
        # u ~ N(0, I). ∫ p(y|z,x) N(z) N(u) dz du.
        nodes, wts = GLLVModels._gauss_hermite(36)
        zz = sqrt(2) .* nodes; wz = wts ./ sqrt(π)
        uu = sqrt(2) .* nodes; wu = wts ./ sqrt(π)
        acc = 0.0
        for (zi, wzi) in zip(zz, wz)
            for (u1, w1) in zip(uu, wu), (u2, w2) in zip(uu, wu)
                xv = μ .+ Lx * [u1, u2]
                ll = sum(logpdf(Poisson(exp(β[t] + b ⋅ xv + Λ[t, 1] * zi)), y[t]) for t in 1:p)
                acc += wzi * w1 * w2 * exp(ll)
            end
        end
        @test ll_lap ≈ log(acc) rtol = 4e-2
    end

    # --- Gate 5: recovery, q=2 correlated predictors, MAR ------------------
    @testset "fit recovers b under MAR (q=2 correlated) and beats complete-case" begin
        Random.seed!(405)
        p, n, K, q = 6, 700, 1, 2
        β = [0.3, 0.6, 0.1, 0.4, -0.2, 0.5]
        Λ = reshape([0.4, 0.3, -0.3, 0.25, 0.2, -0.2], p, K)
        b_true = [0.6, -0.5]
        μ = [0.3, -0.1]
        ρ = 0.5
        Σx = [0.6 ρ*sqrt(0.6*0.5); ρ*sqrt(0.6*0.5) 0.5]
        Lx = cholesky(Σx).L
        Xfull = (μ' .+ randn(n, q) * Lx')
        η = β .+ (Xfull * b_true)' .+ Λ * randn(K, n)
        Y = [rand(Poisson(exp(η[t, s]))) for t in 1:p, s in 1:n]
        y1 = Float64.(Y[1, :])
        pmiss = 1 ./ (1 .+ exp.(-(-0.5 .+ 1.5 .* (y1 .- mean(y1)) ./ std(y1))))
        Random.seed!(2405)
        # missingness on each predictor coordinate independently (MAR on a trait)
        X = Matrix{Union{Missing,Float64}}(Xfull)
        miss1 = rand(n) .< pmiss
        miss2 = rand(n) .< pmiss
        X[miss1, 1] .= missing
        X[miss2, 2] .= missing
        res = fit_gllvm_mi_multi(Poisson(), Y, X; K = K)
        @test res.converged
        @test norm(res.b .- b_true) < 0.25
        # complete-case: sites with ANY missing predictor dropped
        keep = .!(miss1 .| miss2)
        res_cc = fit_gllvm_mi_multi(Poisson(), Y[:, keep], Matrix{Union{Missing,Float64}}(Xfull[keep, :]); K = K)
        @test norm(res.b .- b_true) ≤ norm(res_cc.b .- b_true) + 0.1
    end
end

# G17-F1: the mi() Laplace determinant must use the observed response curvature
# W_obs = −∂²ℓ/∂η² (TMB's joint Hessian), not the Fisher weight. Canonical links
# hide the split. Gamma/log does not: W_obs = α y/μ, W_F = α.
@testset "G17-F1 Gamma log-link Laplace determinant uses observed curvature" begin
    α = 2.5
    β = [0.1, -0.4, 0.6, 0.0]
    Λ = reshape([0.7, -0.45, 0.55, 0.3], 4, 1)
    b_x, μ_x, σ_x2 = 0.8, 0.15, 0.36
    y = [0.12, 4.5, 0.18, 3.2]
    N = ones(Int, length(y))
    x_obs = 0.4
    fam = Gamma(α, 1.0)
    link = LogLink()
    lpx(x) = -0.5 * log(2π) - 0.5 * log(σ_x2) - 0.5 * (x - μ_x)^2 / σ_x2

    # Observed predictor: fold b x into the offset. The reference is the shared
    # Laplace kernel at hessian=:observed, plus the marginal Gaussian density of x.
    ll_xs = GLLVModels.laplace_loglik_site_xs(fam, y, N, Λ, β, link;
        x_obs = x_obs, b_x = b_x, μ_x = μ_x, σ_x2 = σ_x2)
    ll_obs = GLLVModels.laplace_loglik_site(fam, y, N, Λ, β, link;
        offset = b_x * x_obs, hessian = :observed) + lpx(x_obs)
    ll_fish = GLLVModels.laplace_loglik_site(fam, y, N, Λ, β, link;
        offset = b_x * x_obs, hessian = :fisher) + lpx(x_obs)
    @test abs(ll_obs - ll_fish) > 1e-3
    @test ll_xs ≈ ll_obs atol = 1e-8
    Lx = reshape([sqrt(σ_x2)], 1, 1)
    ll_mi = GLLVModels.laplace_loglik_site_mi(fam, y, N, Λ, β, link;
        x = [x_obs], b = [b_x], μ = [μ_x], Lx = Lx)
    @test ll_mi ≈ ll_obs atol = 1e-8

    # Missing predictor: independent Laplace whose log-det weight is the
    # numerical −∂²ℓ/∂η² at the mode (and, as a check, the Fisher weight α).
    function missing_oracle(; observed_logdet::Bool)
        K = size(Λ, 2)
        z = zeros(K)
        x = float(μ_x)
        for _ in 1:100
            η = clamp.(β .+ b_x * x .+ Λ * z, -30.0, 30.0)
            μ = exp.(η)
            s = α .* (y .- μ) ./ μ
            W = α .* y ./ μ
            A = Λ' * (W .* Λ) + I
            c = b_x .* (Λ' * W)
            dd = b_x^2 * sum(W) + 1 / σ_x2
            Δ = ([A c; c' dd]) \ vcat(Λ' * s .- z, b_x * sum(s) - (x - μ_x) / σ_x2)
            z = z .+ Δ[1:K]
            x = x + Δ[K + 1]
            maximum(abs, Δ) < 1e-12 && break
        end
        η = clamp.(β .+ b_x * x .+ Λ * z, -30.0, 30.0)
        μ = exp.(η)
        Wdef = [-ForwardDiff.derivative(e -> ForwardDiff.derivative(
                    ee -> logpdf(Gamma(α, exp(ee) / α), y[t]), e), η[t])
                for t in eachindex(y)]
        @assert maximum(abs, Wdef .- (α .* y ./ μ)) < 1e-8
        W = observed_logdet ? Wdef : fill(α, length(y))
        A = Λ' * (W .* Λ) + I
        c = b_x .* (Λ' * W)
        dd = b_x^2 * sum(W) + 1 / σ_x2
        H = [A c; c' dd]
        ℓ = sum(logpdf(Gamma(α, μ[t] / α), y[t]) for t in eachindex(y))
        return ℓ - 0.5 * dot(z, z) - 0.5 * (x - μ_x)^2 / σ_x2 -
               0.5 * log(σ_x2) - 0.5 * logdet(H)
    end
    ll_mis_obs = missing_oracle(observed_logdet = true)
    ll_mis_fish = missing_oracle(observed_logdet = false)
    ll_xs_mis = GLLVModels.laplace_loglik_site_xs(fam, y, N, Λ, β, link;
        x_obs = nothing, b_x = b_x, μ_x = μ_x, σ_x2 = σ_x2)
    ll_mi_mis = GLLVModels.laplace_loglik_site_mi(fam, y, N, Λ, β, link;
        x = [missing], b = [b_x], μ = [μ_x], Lx = Lx)
    @test abs(ll_mis_obs - ll_mis_fish) > 1e-3
    @test ll_xs_mis ≈ ll_mis_obs atol = 1e-8
    @test ll_mi_mis ≈ ll_mis_obs atol = 1e-8

    # The same fixed parameters, integrated by Gauss–Hermite. The exact
    # observed-Hessian comparison above is the regression; quadrature is the
    # integral check of that Laplace value.
    nodes, wts = GLLVModels._gauss_hermite(40)
    zz = sqrt(2) .* nodes
    wz = wts ./ sqrt(π)
    xx = μ_x .+ sqrt(2 * σ_x2) .* nodes
    wx = wts ./ sqrt(π)
    acc = 0.0
    for (zi, wzi) in zip(zz, wz), (xi, wxi) in zip(xx, wx)
        μq = exp.(β .+ b_x * xi .+ Λ[:, 1] .* zi)
        ℓq = sum(logpdf(Gamma(α, μq[t] / α), y[t]) for t in eachindex(y))
        acc += wzi * wxi * exp(ℓq)
    end
    @test ll_mis_obs ≈ log(acc) rtol = 4e-2
    @test ll_xs_mis ≈ log(acc) rtol = 4e-2
end

@testset "G17-F1 observed-curvature log-det guards positive definiteness" begin
    # A negative weight is kept. When the assembled precision is still PD the
    # log-det is that matrix's; when it is not, the value is −Inf and does not throw.
    Hpd = [1.2 0.1; 0.1 2.0]
    Wneg = [-0.25, 1.1]
    @test GLLVModels._xs_laplace_logdet(Hpd, Wneg) ≈ logdet(Hpd)
    Hbad = [-0.4 0.0; 0.0 2.0]
    @test GLLVModels._xs_laplace_logdet(Hbad, [-1.5, 0.2]) == -Inf
    Hpos = [2.0 0.3; 0.3 1.5]
    @test GLLVModels._xs_laplace_logdet(Hpos, [1.0, 0.4]) ≈ logdet(Hpos)

    # The term subtracted from the site value is +Inf at a non-PD precision.
    @test GLLVModels._xs_half_logdet(Hbad, [-1.5, 0.2]) == Inf
    @test GLLVModels._xs_half_logdet(Hpd, Wneg) ≈ 0.5 * logdet(Hpd)

    # The site value, not only the helper. From z = x = 0 plain Newton on this Beta site stops
    # at a saddle (smallest Hessian eigenvalue -8.26), which used to give the site value. The
    # search must go on to a proper mode. The reference was computed outside the package, in
    # mpmath with 40 digits: the root of the numerically differentiated log posterior near
    # (2.5, 1.25), with the Hessian there by numerical differentiation too.
    # This posterior has a second, higher mode at z = -2.8306, x = -1.4153 (Laplace value
    # -43.7693; the integral is -43.6830). The search is local and does not look for it.
    y = [0.013, 0.98]; n = ones(Int, 2)
    β = [2.1, -1.8]; Λ = ones(2, 1)
    v_xs = GLLVModels.laplace_loglik_site_xs(Beta(10.0, 1.0), y, n, Λ, β, LogitLink();
        x_obs = nothing, b_x = 0.5, μ_x = 0.0, σ_x2 = 1.0)
    v_mi = GLLVModels.laplace_loglik_site_mi(Beta(10.0, 1.0), y, n, Λ, β, LogitLink();
        x = [missing], b = [0.5], μ = [0.0], Lx = ones(1, 1))
    @test v_xs ≈ -46.424835322227273 atol = 1e-8
    @test v_mi ≈ -46.424835322227273 atol = 1e-8
    z_xs, x_xs = GLLVModels._mode_xs(Beta(10.0, 1.0), y, n, Λ, β, LogitLink(), 0.5, 0.0, 1.0)
    z_mi, x_mi = GLLVModels._mode_mi(Beta(10.0, 1.0), y, n, Λ, β, LogitLink(), [0.5], 0.0,
        [0.0], ones(1, 1))
    @test vcat(z_xs, x_xs) ≈ [2.511578143867636, 1.255789071933818] atol = 1e-7
    @test vcat(z_mi, x_mi) ≈ [2.511578143867636, 1.255789071933818] atol = 1e-7

    # A symmetric site: the search starts exactly on a saddle, where the gradient is zero.
    # Its two modes, z = ±2.6541, have the same Laplace value (same mpmath reference).
    ysym = [0.02, 0.98]; βsym = [2.0, -2.0]
    @test GLLVModels.laplace_loglik_site_xs(Beta(10.0, 1.0), ysym, n, Λ, βsym, LogitLink();
        x_obs = nothing, b_x = 0.5, μ_x = 0.0, σ_x2 = 1.0) ≈ -43.223094136319870 atol = 1e-8
    @test GLLVModels.laplace_loglik_site_mi(Beta(10.0, 1.0), ysym, n, Λ, βsym, LogitLink();
        x = [missing], b = [0.5], μ = [0.0], Lx = ones(1, 1)) ≈ -43.223094136319870 atol = 1e-8

    # The gradient at the repaired site agrees with central differences.
    fβ(b) = GLLVModels._site_xs_diffable(Beta(10.0, 1.0), y, n, Λ, b, LogitLink(),
        nothing, 0.5, 0.0, 1.0)
    h = 1e-5
    fd = [(fβ(β .+ h .* (1:2 .== t)) - fβ(β .- h .* (1:2 .== t))) / (2h) for t in 1:2]
    @test ForwardDiff.gradient(fβ, β) ≈ fd rtol = 1e-5

    # An ordinary Beta site keeps its value (same mpmath reference), and its mode is the one
    # plain Newton gives, to the last bit: the second search is not entered.
    yo = [0.62, 0.35, 0.48]; no = ones(Int, 3)
    βo = [0.3, -0.4, 0.1]; Λo = reshape([0.6, -0.3, 0.5], 3, 1)
    zo = zeros(1); xo = 0.0
    for _ in 1:100
        ηo = βo .+ 0.5 * xo .+ Λo * zo
        _, s, W, _ = GLLVModels._xs_glm(Beta(10.0, 1.0), LogitLink(), ηo, no, yo)
        c = 0.5 .* (Λo' * W)
        H = [Λo' * (W .* Λo)+I c; c' 0.5^2 * sum(W)+1/1.0]
        Δ = GLLVModels._safe_solve(H, vcat(Λo' * s .- zo, 0.5 * sum(s) - (xo - 0.0) / 1.0))
        zo = zo .+ Δ[1:1]; xo = xo + Δ[2]
        maximum(abs, Δ) < 1e-9 && break
    end
    z1, x1 = GLLVModels._mode_xs(Beta(10.0, 1.0), yo, no, Λo, βo, LogitLink(), 0.5, 0.0, 1.0)
    @test z1 == zo && x1 == xo
    @test GLLVModels.laplace_loglik_site_xs(Beta(10.0, 1.0), yo, no, Λo, βo, LogitLink();
        x_obs = nothing, b_x = 0.5, μ_x = 0.0, σ_x2 = 1.0) ≈ 1.6808367775389733 atol = 1e-10
    @test GLLVModels.laplace_loglik_site_mi(Beta(10.0, 1.0), yo, no, Λo, βo, LogitLink();
        x = [missing], b = [0.5], μ = [0.0], Lx = ones(1, 1)) ≈ 1.6808367775389733 atol = 1e-10

    # With the predictor observed the site value is never +Inf either.
    for x_obs in -2.0:0.5:3.0
        v = GLLVModels.laplace_loglik_site_xs(Beta(10.0, 1.0), y, n, Λ, β, LogitLink();
            x_obs = x_obs, b_x = 0.5, μ_x = 0.0, σ_x2 = 1.0)
        @test v < Inf
    end
end

# K above the number of traits used to end in a raw `BoundsError` from the warm start.
@testset "fit_gllvm_mi_multi: K > p is an ArgumentError" begin
    rng = MersenneTwister(5)
    pk, nk = 4, 40
    Yk = Float64.(rand.(rng, Poisson.(exp.(0.3 .* randn(rng, pk, nk)))))
    Xk = Matrix{Union{Missing,Float64}}(randn(rng, nk, 2))
    Xk[4, 1] = missing
    for K in (pk + 1, pk + 2)
        err = try fit_gllvm_mi_multi(Poisson(), Yk, Xk; K = K); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("K must be at most the number of traits", err.msg)
    end
    fk = fit_gllvm_mi_multi(Poisson(), Yk, Xk; K = pk)
    @test isfinite(fk.logLik) && size(fk.Λ) == (pk, pk)
end
