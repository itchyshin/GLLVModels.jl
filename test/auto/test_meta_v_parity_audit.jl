using Test
using GLLVModels
using Distributions
using ForwardDiff
using LinearAlgebra
using Random
using Statistics

# Zero-shared-code dense MVN log-likelihood evaluator for independent verification.
function _dense_mvn_loglik(y::AbstractVector{Float64}, mu::AbstractVector{Float64},
        Sigma::AbstractMatrix{Float64})
    S = 0.5 .* (Sigma .+ transpose(Sigma))
    return logpdf(MvNormal(mu, Symmetric(S)), y)
end

# Central finite-difference Hessian for independent SE verification.
function _central_fd_hessian(f, x::AbstractVector{Float64}; h::Float64=1e-5)
    p = length(x)
    H = zeros(Float64, p, p)
    f0 = f(x)
    for i in 1:p
        ei = zeros(Float64, p); ei[i] = h
        H[i, i] = (f(x .+ ei) - 2 * f0 + f(x .- ei)) / (h * h)
        for j in (i + 1):p
            ej = zeros(Float64, p); ej[j] = h
            val = (f(x .+ ei .+ ej) - f(x .+ ei .- ej) - f(x .- ei .+ ej) + f(x .- ei .- ej)) / (4 * h * h)
            H[i, j] = val
            H[j, i] = val
        end
    end
    return H
end

function _trait_design(trait::AbstractVector{Int}, T::Int)
    X = zeros(Float64, length(trait), T)
    for (i, t) in enumerate(trait)
        X[i, t] = 1.0
    end
    return X
end

function _build_kvl_sigma_independent(Lambda::AbstractMatrix{Float64}, psi::AbstractVector{Float64},
        sigma2::Float64, trait::AbstractVector{Int}, unit::AbstractVector{Int},
        V::AbstractMatrix{Float64}; ridge::Float64=GLLVModels._KNOWN_V_LAPLACE_RIDGE)
    n = length(trait)
    SB = Lambda * transpose(Lambda) + Diagonal(psi)
    Sigma = Matrix{Float64}(V)
    for j in 1:n, i in 1:n
        if unit[i] == unit[j]
            Sigma[i, j] += SB[trait[i], trait[j]]
        end
    end
    for i in 1:n
        Sigma[i, i] += sigma2 + ridge
    end
    return Sigma
end

@testset "meta_V and meta_known_V R API parity" begin
    V = [0.04 0.02; 0.02 0.04]
    # Positional, keyword V, and positional type forms (matching R's meta_V(V = V, type = "exact"))
    for m in (
        meta_V(V),
        meta_V(V; type="exact"),
        meta_V(V, "exact"),
        meta_V(; V=V),
        meta_V(; V=V, type="exact"),
    )
        @test m isa MetaVTerm
        @test m.type == "exact"
    end

    for m in (
        meta_known_V(V),
        meta_known_V(V; type="exact"),
        meta_known_V(V, "exact"),
        meta_known_V(; V=V),
        meta_known_V(; V=V, type="exact"),
    )
        @test m isa MetaVTerm
        @test m.type == "exact"
    end

    @test_throws ArgumentError meta_V(V, "proportional")
    @test_throws ArgumentError meta_V(; V=V, type="proportional")
    @test_throws ArgumentError meta_known_V(V, "proportional")
    @test_throws ArgumentError meta_known_V(; V=V, type="invalid")
    @test_throws TypeError meta_V(V; type=:exact)
    @test_throws UndefKeywordError meta_V()
    @test_throws UndefKeywordError meta_known_V()
end

@testset "block_V exact covariance, symmetry, and edge-case refusals" begin
    # Exact bitwise diagonal and symmetry even for non-power-of-two variances
    vars = [0.03, 0.07, 0.11]
    V = block_V(["s1", "s1", "s1"], vars; rho_within=0.3)
    @test issymmetric(V)
    @test diag(V) == vars
    @test isposdef(Symmetric(V))
    @test isapprox(V[1, 2], 0.3 * sqrt(0.03) * sqrt(0.07); atol=1e-15)
    @test isapprox(V[2, 3], 0.3 * sqrt(0.07) * sqrt(0.11); atol=1e-15)

    # Unordered / interleaved clusters + singleton cluster
    study_mix = ["b", "a", "b", "c", "a"]
    var_mix = [0.04, 0.09, 0.16, 0.25, 0.01]
    V_mix = block_V(study_mix, var_mix; rho_within=(a=0.4, b=-0.2, c=0.9))
    @test issymmetric(V_mix)
    @test diag(V_mix) == var_mix
    @test isposdef(Symmetric(V_mix))
    @test isapprox(V_mix[1, 3], -0.2 * sqrt(0.04) * sqrt(0.16); atol=1e-15)
    @test isapprox(V_mix[2, 5], 0.4 * sqrt(0.09) * sqrt(0.01); atol=1e-15)
    @test V_mix[1, 2] == 0.0 && V_mix[4, 1] == 0.0 && V_mix[4, 2] == 0.0 && V_mix[4, 5] == 0.0

    # rho_within = 0 gives exact bitwise Diagonal
    V_zero = block_V(study_mix, var_mix; rho_within=0.0)
    @test V_zero == Matrix(Diagonal(var_mix))

    # Integer study IDs with Dict and Vector{Pair} rho_within
    V_int_dict = block_V([2, 1, 2, 1], [0.04, 0.09, 0.04, 0.09]; rho_within=Dict(1 => 0.2, 2 => 0.6))
    V_int_pair = block_V([2, 1, 2, 1], [0.04, 0.09, 0.04, 0.09]; rho_within=[1 => 0.2, 2 => 0.6])
    @test V_int_dict == V_int_pair
    @test issymmetric(V_int_dict)
    @test isapprox(V_int_dict[1, 3], 0.6 * 0.04; atol=1e-15)
    @test isapprox(V_int_dict[2, 4], 0.2 * 0.09; atol=1e-15)

    # Zero sampling variance produces PSD (not negative definite) matrix
    V_zvar = block_V(["s1", "s1"], [0.0, 0.04]; rho_within=0.5)
    @test issymmetric(V_zvar)
    @test V_zvar == [0.0 0.0; 0.0 0.04]
    @test minimum(eigvals(Symmetric(V_zvar))) >= -1e-15

    # Empty input: valid rho -> 0x0; invalid rho -> ArgumentError
    @test size(block_V(String[], Float64[]; rho_within=0.5)) == (0, 0)
    @test_throws ArgumentError block_V(String[], Float64[]; rho_within=1.0)
    @test_throws ArgumentError block_V(String[], Float64[]; rho_within=-1.0)
    @test_throws ArgumentError block_V(String[], Float64[]; rho_within=Inf)

    # Non-finite sampling_var refusals (Inf, -Inf, NaN, missing, negative, Bool)
    @test_throws ArgumentError block_V(["s1", "s1"], [0.1, Inf]; rho_within=0.0)
    @test_throws ArgumentError block_V(["s1", "s1"], [0.1, Inf]; rho_within=0.5)
    @test_throws ArgumentError block_V(["s1", "s1"], [0.1, -Inf]; rho_within=0.5)
    @test_throws ArgumentError block_V(["s1", "s1"], [0.1, NaN]; rho_within=0.5)
    @test_throws ArgumentError block_V(["s1", "s1"], [0.1, missing]; rho_within=0.5)
    @test_throws ArgumentError block_V(["s1", "s1"], [0.1, -1e-6]; rho_within=0.5)
    @test_throws ArgumentError block_V(["s1", "s1"], [true, false]; rho_within=0.5)

    # Bool and non-finite rho_within refusals across all containers
    @test_throws ArgumentError block_V(["s1"], [0.1]; rho_within=false)
    @test_throws ArgumentError block_V(["s1"], [0.1]; rho_within=[false])
    @test_throws ArgumentError block_V(["s1"], [0.1]; rho_within=(s1=false,))
    @test_throws ArgumentError block_V(["s1"], [0.1]; rho_within=Dict("s1" => true))
    @test_throws ArgumentError block_V(["s1"], [0.1]; rho_within=["s1" => false])
    @test_throws ArgumentError block_V(["s1", "s1"], [0.1, 0.1]; rho_within=Inf)
    @test_throws ArgumentError block_V(["s1", "s1"], [0.1, 0.1]; rho_within=-Inf)
    @test_throws ArgumentError block_V(["s1", "s1"], [0.1, 0.1]; rho_within=missing)

    # Non-PSD boundary rho <= -1/(m - 1) refused; just above accepted
    @test_throws ArgumentError block_V(fill("s", 5), fill(0.05, 5); rho_within=-0.25)
    @test_throws ArgumentError block_V(fill("s", 5), fill(0.05, 5); rho_within=-0.26)
    V_near_bdy = block_V(fill("s", 5), fill(0.05, 5); rho_within=-0.24)
    @test isposdef(Symmetric(V_near_bdy))

    # Bad study_id refusals
    @test_throws ArgumentError block_V([1.5, 2.0], [0.1, 0.2])
    @test_throws ArgumentError block_V([true, false], [0.1, 0.2])
    @test_throws ArgumentError block_V([1.0, NaN], [0.1, 0.2])
    @test_throws ArgumentError block_V([1.0, Inf], [0.1, 0.2])
end

@testset "K=0 known-V Gaussian marginal: dense MVN, optimality, SEs, and scale" begin
    rng = Xoshiro(20261227)
    n = 24
    study = repeat(["s$i" for i in 1:8]; inner=3)
    svar = 0.03 .+ 0.05 .* rand(rng, n)
    X = hcat(ones(n), randn(rng, n))
    beta_true = [0.7, -0.4]

    for (label, V) in [
        ("diagonal V", Matrix(Diagonal(svar))),
        ("block_V rho=0.6", block_V(study, svar; rho_within=0.6)),
        ("V = 0 (plain Gaussian)", zeros(n, n)),
    ]
        @testset "$label" begin
            Σ_gen = Symmetric(V + 0.25 * I)
            y = X * beta_true + rand(rng, MvNormal(zeros(n), Σ_gen))
            fit = GLLVModels._fit_gaussian_known_v(y, X, V, meta_V(V))
            @test fit.converged

            # 1. Exact marginal log-likelihood vs zero-shared-code MvNormal
            Σ_hat = V + (fit.sigma2 + GLLVModels._KNOWN_V_LAPLACE_RIDGE) * I
            ll_ref = _dense_mvn_loglik(y, X * fit.beta, Matrix{Float64}(Σ_hat))
            @test isapprox(fit.loglik, ll_ref; atol=1e-11, rtol=1e-11)

            # 2. Gradient optimality (Brent() derivative-free precision is ~sqrt(eps) in ls,
            #    so |∇| ≈ sqrt(eps) * H[q+1,q+1] ~ 1e-6)
            Vridge = V + GLLVModels._KNOWN_V_LAPLACE_RIDGE * I
            th = vcat(fit.beta, 0.5 * log(fit.sigma2))
            f_nll = p -> GLLVModels._known_v_joint_nll(p, y, X, Vridge)
            g = ForwardDiff.gradient(f_nll, th)
            @test maximum(abs, g) < 1e-5

            # 3. Hessian PD and SEs vs central-FD observed information
            H_fd = _central_fd_hessian(f_nll, th; h=1e-5)
            @test isposdef(Symmetric(H_fd))
            se_fd = sqrt.(diag(inv(Symmetric(H_fd))))
            @test maximum(abs, fit.se_beta - se_fd[1:2]) < 1e-6
            @test abs(fit.se_log_sigma - se_fd[3]) < 1e-6
            @test isapprox(fit.se_sigma2, 2 * fit.sigma2 * fit.se_log_sigma; atol=1e-12)
        end
    end

    # Large-scale y (sd ~ 1000): adaptive upper bracket finds true MLE
    y_big = 5000.0 .+ 1000.0 .* randn(rng, 30)
    X_big = ones(30, 1)
    V_big = Matrix{Float64}(0.1I, 30, 30)
    fit_big = GLLVModels._fit_gaussian_known_v(y_big, X_big, V_big, meta_V(V_big))
    @test fit_big.converged
    g_big = ForwardDiff.gradient(
        p -> GLLVModels._known_v_joint_nll(p, y_big, X_big, V_big + GLLVModels._KNOWN_V_LAPLACE_RIDGE * I),
        vcat(fit_big.beta, 0.5 * log(fit_big.sigma2)))
    @test maximum(abs, g_big) < 1e-5
    @test isapprox(fit_big.beta[1], mean(y_big); atol=1e-8)

    # Boundary sigma2 -> 0: converges cleanly and matches dense MVN
    y_small = 1.0 .+ 0.01 .* randn(rng, 20)
    V_large = Matrix{Float64}(10.0I, 20, 20)
    fit_bdy = GLLVModels._fit_gaussian_known_v(y_small, ones(20, 1), V_large, meta_V(V_large))
    @test isfinite(fit_bdy.loglik)
    @test fit_bdy.sigma2 < 1e-6
    ll_bdy = _dense_mvn_loglik(y_small, fill(fit_bdy.beta[1], 20),
        V_large + (fit_bdy.sigma2 + GLLVModels._KNOWN_V_LAPLACE_RIDGE) * I)
    @test isapprox(fit_bdy.loglik, ll_bdy; atol=1e-11)

    # Symmetry tolerance: 1e-12 round-off accepted, 1e-5 asymmetry refused
    V_tiny = copy(V_big)
    V_tiny[1, 2] = 1e-12
    fit_tiny = GLLVModels._fit_gaussian_known_v(y_big, X_big, V_tiny, meta_V(V_tiny))
    @test fit_tiny.converged
    V_bad_asym = copy(V_big)
    V_bad_asym[1, 2] = 1e-5
    @test_throws ArgumentError GLLVModels._fit_gaussian_known_v(y_big, X_big, V_bad_asym, meta_V(V_bad_asym))
end

@testset "K=1, K=2 known-V latent marginal: dense MVN, missingness, V=0, optimality, SEs" begin
    rng = Xoshiro(20261228)

    function _sim_latent_case(U::Int, T::Int, d::Int; rho::Float64=0.0, drop_frac::Float64=0.0,
            zero_V::Bool=false, zero_psi::Bool=false, big_unit_ids::Bool=false)
        trait_full = repeat(1:T, U)
        unit_base = repeat(1:U; inner=T)
        keep = [rand(rng) >= drop_frac for _ in eachindex(trait_full)]
        # Ensure every trait appears at least once
        for t in 1:T
            if !any(i -> keep[i] && trait_full[i] == t, eachindex(trait_full))
                keep[findfirst(==(t), trait_full)] = true
            end
        end
        trait = trait_full[keep]
        unit = big_unit_ids ? (100_000 .* unit_base[keep] .+ 7) : unit_base[keep]
        n = length(trait)
        X = _trait_design(trait, T)
        beta_t = range(-0.5, 0.8; length=T) |> collect
        L_true = zeros(T, d)
        for j in 1:d, i in j:T
            L_true[i, j] = (i == j ? 0.8 : 0.4 * (-1)^(i + j)) / j
        end
        psi_true = zero_psi ? zeros(T) : fill(0.15, T)
        V = if zero_V
            zeros(n, n)
        else
            svar = 0.04 .+ 0.04 .* rand(rng, n)
            rho == 0.0 ? Matrix(Diagonal(svar)) : block_V(unit, svar; rho_within=rho)
        end
        Σ_gen = _build_kvl_sigma_independent(L_true, psi_true, 0.0, trait, unit, V; ridge=0.0)
        # Add tiny jitter if V=0 and psi=0 so MvNormal is strictly PD
        Σ_gen_pd = Σ_gen + 1e-8 * I
        y = X * beta_t + rand(rng, MvNormal(zeros(n), Symmetric(Σ_gen_pd)))
        return y, X, trait, unit, V
    end

    cases = [
        ("K=1 diagonal V unique=true", 35, 3, 1, 0.0, 0.0, false, false, false, true),
        ("K=1 block_V unique=false", 35, 3, 1, 0.5, 0.0, false, false, false, false),
        ("K=2 block_V missing responses", 45, 4, 2, 0.4, 0.15, false, false, false, true),
        ("K=1 non-contiguous large unit IDs", 30, 3, 1, 0.3, 0.1, false, false, true, true),
        ("K=1 boundary psi -> 0", 40, 3, 1, 0.0, 0.0, false, true, false, true),
    ]

    for (label, U, T, d, rho, drop_frac, zero_V, zero_psi, big_ids, use_unique) in cases
        @testset "$label" begin
            y, X, trait, unit, V = _sim_latent_case(U, T, d;
                rho=rho, drop_frac=drop_frac, zero_V=zero_V, zero_psi=zero_psi, big_unit_ids=big_ids)
            fit = GLLVModels._fit_gaussian_known_v_latent(y, X, trait, unit, V, meta_V(V);
                d=d, unique=use_unique)
            @test fit.converged
            @test fit.marker_type == "exact"

            # 1. Exact marginal log-likelihood vs zero-shared-code MvNormal
            Σ_hat = _build_kvl_sigma_independent(fit.Lambda, fit.psi, fit.sigma2, trait, unit, V)
            ll_ref = _dense_mvn_loglik(y, X * fit.beta, Σ_hat)
            @test isapprox(fit.loglik, ll_ref; atol=1e-10, rtol=1e-10)

            # 2. Gradient optimality & central-FD SE verification
            n = length(y)
            q = size(X, 2)
            Vridge = V + GLLVModels._KNOWN_V_LAPLACE_RIDGE * I
            spec = (n=n, T=T, d=d, unique=use_unique, sigma_estimated=fit.sigma_estimated,
                sigma_fixed=sqrt(fit.sigma2), trait=trait,
                same=[unit[i] == unit[j] for i in 1:n, j in 1:n])
            theta_hat = Float64[fit.Lambda[i, j] for j in 1:d for i in j:T]
            use_unique && append!(theta_hat, sqrt.(fit.psi))
            fit.sigma_estimated && push!(theta_hat, 0.5 * log(fit.sigma2))
            full = vcat(fit.beta, theta_hat)
            f_joint = p -> GLLVModels._kvl_joint_nll(p, y, X, Vridge, spec)
            g = ForwardDiff.gradient(f_joint, full)
            @test maximum(abs, g) < 1e-6

            # Central-FD observed information SEs for beta
            H_fd = _central_fd_hessian(f_joint, full; h=1e-5)
            @test isposdef(Symmetric(H_fd))
            se_fd = sqrt.(diag(inv(Symmetric(H_fd))))
            @test maximum(abs, fit.se_beta - se_fd[1:q]) < 1e-5
        end
    end

    # V = 0 reduces identically to plain Gaussian GLLVM (with the documented 1e-8 Laplace ridge)
    @testset "V = 0 reduces identically to plain Gaussian GLLVM" begin
        y, X, trait, unit, V0 = _sim_latent_case(35, 3, 1; zero_V=true)
        fit_kvl = GLLVModels._fit_gaussian_known_v_latent(y, X, trait, unit, V0, meta_V(V0);
            d=1, unique=false)
        @test fit_kvl.converged
        @test fit_kvl.sigma_estimated

        # Independent plain Gaussian GLLVM marginal: Σ_ij = (ΛΛ')[t_i, t_j] 1{u_i=u_j} + (σ² + 1e-8) δ_ij
        Σ_plain = _build_kvl_sigma_independent(fit_kvl.Lambda, zeros(3), fit_kvl.sigma2,
            trait, unit, zeros(length(y), length(y)))
        ll_plain = _dense_mvn_loglik(y, X * fit_kvl.beta, Σ_plain)
        @test isapprox(fit_kvl.loglik, ll_plain; atol=1e-11)

        # Verify stationary point wrt plain Gaussian GLLVM parameters (β, Λ, log(σ² + 1e-8))
        Σ_no_ridge = _build_kvl_sigma_independent(fit_kvl.Lambda, zeros(3),
            fit_kvl.sigma2 + GLLVModels._KNOWN_V_LAPLACE_RIDGE, trait, unit,
            zeros(length(y), length(y)); ridge=0.0)
        @test isapprox(fit_kvl.loglik, _dense_mvn_loglik(y, X * fit_kvl.beta, Σ_no_ridge); atol=1e-12)
    end

    # Edge case: n = 1 does not poison sigma_fixed or _kvl_start with NaN
    @testset "n = 1 no NaN in start/sigma_fixed" begin
        fit1 = GLLVModels._fit_gaussian_known_v_latent([0.5], ones(1, 1), [1], [1],
            reshape([0.1], 1, 1), meta_V(reshape([0.1], 1, 1)); d=1, unique=true)
        @test isfinite(fit1.loglik)
        @test isfinite(fit1.sigma2)
        @test all(isfinite, fit1.beta)
    end

    # Refusals: non-PSD V, asymmetric V, dimension mismatches
    y4 = [0.1, 0.2, 0.3, 0.4]
    X4 = _trait_design([1, 2, 1, 2], 2)
    V_neg = [-1.0 0.0 0.0 0.0; 0.0 0.1 0.0 0.0; 0.0 0.0 0.1 0.0; 0.0 0.0 0.0 0.1]
    V_asym = [0.1 0.05 0.0 0.0; 0.0 0.1 0.0 0.0; 0.0 0.0 0.1 0.0; 0.0 0.0 0.0 0.1]
    m4 = meta_V(Matrix(0.1I, 4, 4))
    @test_throws ArgumentError GLLVModels._fit_gaussian_known_v_latent(y4, X4, [1, 2, 1, 2], [1, 1, 2, 2], V_neg, m4)
    @test_throws ArgumentError GLLVModels._fit_gaussian_known_v_latent(y4, X4, [1, 2, 1, 2], [1, 1, 2, 2], V_asym, m4)
    @test_throws ArgumentError GLLVModels._fit_gaussian_known_v_latent(y4, X4[1:3, :], [1, 2, 1, 2], [1, 1, 2, 2], Matrix(0.1I, 4, 4), m4)
end

@testset "Poisson known-V Laplace and exact-pair marginal verification" begin
    # Poisson with block_V (correlated sampling errors)
    study = ["s1", "s1", "s2", "s2", "s3", "s3"]
    svar = [0.15, 0.20, 0.10, 0.25, 0.18, 0.12]
    V_blk = block_V(study, svar; rho_within=0.5)
    y_pois = [2, 4, 1, 3, 0, 2]
    X_pois = [1.0 0.0; 1.0 0.0; 1.0 0.0; 0.0 1.0; 0.0 1.0; 0.0 1.0]
    fit_p = GLLVModels._fit_poisson_known_v(y_pois, X_pois, V_blk, meta_V(V_blk))
    @test fit_p.converged
    Vridge = V_blk + GLLVModels._KNOWN_V_LAPLACE_RIDGE * I
    C_v = cholesky(Symmetric(Vridge))
    Vinv = Matrix{Float64}(inv(C_v))
    logdetV = logdet(C_v)
    obj_p = b -> GLLVModels._poisson_known_v_nll(b, Float64.(y_pois), X_pois, Vinv, logdetV)
    @test maximum(abs, ForwardDiff.gradient(obj_p, fit_p.beta)) < 1e-7
    e_mode, mu_mode, _, ok_mode = GLLVModels._poisson_known_v_mode(fit_p.beta, Float64.(y_pois), X_pois, Vinv)
    @test ok_mode
    @test maximum(abs, Vinv * e_mode - (Float64.(y_pois) - mu_mode)) < 1e-9
    H_p_fd = _central_fd_hessian(obj_p, fit_p.beta; h=1e-5)
    @test isposdef(Symmetric(H_p_fd))
    @test maximum(abs, fit_p.se_beta - sqrt.(diag(inv(Symmetric(H_p_fd))))) < 1e-5

    # Exact-pair marginal NLL vs zero-shared-code MvNormal (2 units x 2 traits, block V and V=nothing)
    K_phy = [1.0 0.6; 0.6 1.0]
    K_tip = [1.0 0.0; 0.0 1.0]
    uid = [1, 1, 2, 2]
    tid = [1, 2, 1, 2]
    X_ep = _trait_design(tid, 2)
    y_ep = [0.3, -0.4, 0.7, 0.1]
    beta_ep = [0.2, -0.1]
    theta_ep = [0.7, -0.3, 0.4, 0.5]
    psi_ep = [0.12, 0.18, 0.09, 0.15]
    V_ep = block_V(uid, [0.04, 0.05, 0.03, 0.06]; rho_within=0.4)

    S1 = theta_ep[1:2] * transpose(theta_ep[1:2]) + Diagonal(psi_ep[1:2])
    S2 = theta_ep[3:4] * transpose(theta_ep[3:4]) + Diagonal(psi_ep[3:4])
    Σ_ep = [S1[tid[i], tid[j]] * K_phy[uid[i], uid[j]] + S2[tid[i], tid[j]] * K_tip[uid[i], uid[j]]
            for i in 1:4, j in 1:4]
    nll_with_V = GLLVModels._exact_pair_marginal_nll(beta_ep, theta_ep, psi_ep, y_ep, X_ep, uid, tid, K_phy, K_tip, V_ep)
    @test isapprox(-nll_with_V, _dense_mvn_loglik(y_ep, X_ep * beta_ep, Σ_ep + V_ep); atol=1e-12)
    nll_no_V = GLLVModels._exact_pair_marginal_nll(beta_ep, theta_ep, psi_ep, y_ep, X_ep, uid, tid, K_phy, K_tip, nothing)
    @test isapprox(-nll_no_V, _dense_mvn_loglik(y_ep, X_ep * beta_ep, Σ_ep); atol=1e-12)
end
