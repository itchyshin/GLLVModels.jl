using Test
using GLLVModels
using Random
using LinearAlgebra
using Distributions

# Independent textbook Gaussian marginal NLL for X_lv (no phylo, no fixed-effect X),
# evaluated on plain Float64 vectors so we can verify Wald SEs independently of
# gaussian_lv_nll_packed and ForwardDiff.
function _indep_gaussian_xlv_nll(θ::AbstractVector{Float64}, Y::AbstractMatrix,
                                 X_lv::AbstractMatrix, p::Int, K::Int)
    n = size(Y, 2)
    q_lv = size(X_lv, 2)
    a = reshape(θ[1:(q_lv * K)], q_lv, K)
    σ = exp(θ[q_lv * K + 1])
    Λ = GLLVModels.unpack_lambda(θ[(q_lv * K + 2):end], p, K)
    Σy = Λ * Λ' + (σ^2) * Matrix{Float64}(I, p, p)
    F = cholesky(Symmetric(Σy))
    ld = logdet(F)
    μ = Λ * (X_lv * a)'
    total = 0.0
    @inbounds for s in 1:n
        d = Y[:, s] .- μ[:, s]
        total += 0.5 * (ld + dot(d, F \ d) + p * log(2π))
    end
    return total
end

# Independent central finite-difference Hessian (does not call GLLVModels._fd_hessian).
function _indep_fd_hessian(f, x::AbstractVector{Float64})
    m = length(x)
    H = Matrix{Float64}(undef, m, m)
    f0 = f(x)
    h = [1e-4 * max(abs(x[i]), 1.0) for i in 1:m]
    for i in 1:m
        xp = copy(x); xp[i] += h[i]
        xm = copy(x); xm[i] -= h[i]
        H[i, i] = (f(xp) - 2.0 * f0 + f(xm)) / (h[i]^2)
        for j in (i + 1):m
            xpp = copy(x); xpp[i] += h[i]; xpp[j] += h[j]
            xpm = copy(x); xpm[i] += h[i]; xpm[j] -= h[j]
            xmp = copy(x); xmp[i] -= h[i]; xmp[j] += h[j]
            xmm = copy(x); xmm[i] -= h[i]; xmm[j] -= h[j]
            val = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4.0 * h[i] * h[j])
            H[i, j] = val
            H[j, i] = val
        end
    end
    return H
end

const _AXIS_EXPECTED_COLS = (
    :level, :axis, :predictor, :estimate, :std_error, :lower, :upper,
    :rotation_status, :uncertainty_status, :conf_level, :method, :pd_hessian,
)

@testset "G14 Wald axis-effect intervals in extract_lv_effects" begin
    @testset "Gaussian K = 1, q_lv = 2: schema, ordering, conf_level, defaults, independent SE" begin
        rng = MersenneTwister(20261221)
        p, n, K, q_lv = 5, 200, 1, 2
        x1 = collect(range(-1.2, 1.2; length = n))
        x2 = x1 .^ 2 .- 0.48
        X_lv = hcat(x1, x2)
        Λ_true = reshape([0.75, -0.5, 0.4, 0.3, -0.35], p, K)
        α_true = reshape([0.65, -0.4], q_lv, K)
        Z = X_lv * α_true .+ randn(rng, n, K)
        Y = Λ_true * Z' .+ 0.35 .* randn(rng, p, n)

        fit = fit_gaussian_gllvm(Y; K = K, X_lv = X_lv,
                                 λ_init = Λ_true, alpha_lv_init = α_true,
                                 σ_eps_init = 0.35, iterations = 300)
        @test fit.converged

        # Default point-estimate returns remain unchanged matrices.
        B_mat = extract_lv_effects(fit)
        A_mat = extract_lv_effects(fit; type = :axis_effect)
        @test B_mat isa Matrix{Float64}
        @test size(B_mat) == (p, q_lv)
        @test B_mat == fit.pars.Λ * fit.pars.alpha_lv'
        @test A_mat isa Matrix{Float64}
        @test size(A_mat) == (q_lv, K)
        @test A_mat == fit.pars.alpha_lv
        @test extract_lv_effects(fit; r_defaults = true) == A_mat

        # Trait-effect CI route remains unchanged.
        tr_tbl = extract_lv_effects(fit; method = :wald, Y = Y, X_lv = X_lv, conf_level = 0.90)
        tr_ref = confint_lv_effects(fit, Y, X_lv; method = :wald, level = 0.90)
        @test tr_tbl.estimate == tr_ref.estimate
        @test tr_tbl.se == tr_ref.se
        @test tr_tbl.lower == tr_ref.lower
        @test tr_tbl.upper == tr_ref.upper

        # Axis-effect Wald table.
        tbl = extract_lv_effects(fit; type = :axis_effect, method = :wald, Y = Y, X_lv = X_lv)
        @test tbl isa NamedTuple
        @test propertynames(tbl) == _AXIS_EXPECTED_COLS
        @test length(tbl.estimate) == q_lv * K
        @test tbl.level == fill("unit", q_lv * K)
        @test tbl.axis == ["LV1", "LV1"]
        @test tbl.predictor == ["x1", "x2"]
        @test tbl.estimate == vec(fit.pars.alpha_lv)
        @test reshape(tbl.estimate, q_lv, K) == A_mat
        @test tbl.rotation_status == fill("axis_scale_rotation_dependent", q_lv * K)
        @test tbl.uncertainty_status == fill("wald_fixed_hessian_no_ci_validation", q_lv * K)
        @test tbl.conf_level == 0.95
        @test tbl.method == :wald
        @test tbl.pd_hessian == true
        @test all(isfinite, tbl.std_error) && all(>(0), tbl.std_error)
        @test all(tbl.lower .< tbl.estimate .< tbl.upper)

        z95 = quantile(Normal(), 0.975)
        @test tbl.lower ≈ tbl.estimate .- z95 .* tbl.std_error rtol = 1e-12
        @test tbl.upper ≈ tbl.estimate .+ z95 .* tbl.std_error rtol = 1e-12

        # String options and r_defaults = true produce identical results.
        tbl_str = extract_lv_effects(fit; type = "axis_effect", level = "unit",
                                     method = "wald", Y = Y, X_lv = X_lv)
        tbl_rdef = extract_lv_effects(fit; r_defaults = true, method = :wald,
                                      Y = Y, X_lv = X_lv)
        @test tbl_str == tbl
        @test tbl_rdef == tbl

        # conf_level controls interval width while keeping estimate and std_error fixed.
        tbl90 = extract_lv_effects(fit; type = :axis_effect, method = :wald,
                                   conf_level = 0.90, Y = Y, X_lv = X_lv)
        z90 = quantile(Normal(), 0.95)
        @test tbl90.conf_level == 0.90
        @test tbl90.estimate == tbl.estimate
        @test tbl90.std_error == tbl.std_error
        @test tbl90.lower ≈ tbl90.estimate .- z90 .* tbl90.std_error rtol = 1e-12
        @test tbl90.upper ≈ tbl90.estimate .+ z90 .* tbl90.std_error rtol = 1e-12
        @test all((tbl90.upper .- tbl90.lower) .< (tbl.upper .- tbl.lower))

        # :wald_t_unit on GllvmFit uses unit-df t critical with identical SE.
        tbl_t = extract_lv_effects(fit; type = :axis_effect, method = :wald_t_unit,
                                   Y = Y, X_lv = X_lv)
        tcrit = quantile(TDist(max(n - K - 1, 1)), 0.975)
        @test tbl_t.method == :wald_t_unit
        @test tbl_t.estimate == tbl.estimate
        @test tbl_t.std_error == tbl.std_error
        @test tbl_t.uncertainty_status == fill("wald_t_unit_fixed_hessian_no_ci_validation", q_lv * K)
        @test tbl_t.upper .- tbl_t.estimate ≈ tcrit .* tbl_t.std_error rtol = 1e-12
        @test all((tbl_t.upper .- tbl_t.lower) .> (tbl.upper .- tbl.lower))

        # Independent check of standard errors via textbook MvNormal NLL + independent FD Hessian.
        H_indep = _indep_fd_hessian(θ -> _indep_gaussian_xlv_nll(θ, Y, X_lv, p, K),
                                    collect(Float64, fit.pars.θ_packed))
        @test isposdef(Symmetric((H_indep .+ H_indep') ./ 2))
        Σ_indep = inv(Symmetric((H_indep .+ H_indep') ./ 2))
        se_indep = sqrt.(diag(Σ_indep)[1:(q_lv * K)])
        @test tbl.std_error ≈ se_indep rtol = 1e-4
    end

    @testset "Gaussian K = 2, q_lv = 2: multi-axis ordering and independent SE check" begin
        rng = MersenneTwister(20261222)
        p, n, K, q_lv = 5, 220, 2, 2
        x1 = collect(range(-1.2, 1.2; length = n))
        x2 = x1 .^ 2 .- 0.48
        X_lv = hcat(x1, x2)
        Λ_true = [0.8   0.0;
                  0.4   0.75;
                 -0.5   0.35;
                  0.3  -0.6;
                 -0.25  0.45]
        α_true = [0.6  -0.45;
                 -0.35  0.55]
        Z = X_lv * α_true .+ randn(rng, n, K)
        Y = Λ_true * Z' .+ 0.35 .* randn(rng, p, n)

        fit = fit_gaussian_gllvm(Y; K = K, X_lv = X_lv,
                                 λ_init = Λ_true, alpha_lv_init = α_true,
                                 σ_eps_init = 0.35, iterations = 400)
        @test fit.converged

        tbl = extract_lv_effects(fit; type = :axis_effect, method = :wald, Y = Y, X_lv = X_lv)
        @test propertynames(tbl) == _AXIS_EXPECTED_COLS
        @test tbl.level == fill("unit", 4)
        # Column-major order of alpha_lv (q_lv × K): predictor varies fastest, axis slowest.
        @test tbl.axis == ["LV1", "LV1", "LV2", "LV2"]
        @test tbl.predictor == ["x1", "x2", "x1", "x2"]
        @test tbl.estimate == [
            fit.pars.alpha_lv[1, 1],
            fit.pars.alpha_lv[2, 1],
            fit.pars.alpha_lv[1, 2],
            fit.pars.alpha_lv[2, 2],
        ]
        @test tbl.estimate == vec(fit.pars.alpha_lv)
        @test tbl.rotation_status == fill("axis_scale_rotation_dependent", 4)
        @test tbl.uncertainty_status == fill("wald_fixed_hessian_no_ci_validation", 4)
        @test tbl.pd_hessian == true
        @test all(isfinite, tbl.std_error) && all(>(0), tbl.std_error)
        @test all(tbl.lower .< tbl.estimate .< tbl.upper)

        H_indep = _indep_fd_hessian(θ -> _indep_gaussian_xlv_nll(θ, Y, X_lv, p, K),
                                    collect(Float64, fit.pars.θ_packed))
        @test isposdef(Symmetric((H_indep .+ H_indep') ./ 2))
        Σ_indep = inv(Symmetric((H_indep .+ H_indep') ./ 2))
        se_indep = sqrt.(diag(Σ_indep)[1:(q_lv * K)])
        @test tbl.std_error ≈ se_indep rtol = 1e-4
    end

    @testset "Gaussian Model A phylo × X_lv" begin
        rng = MersenneTwister(2024)
        p, n, K, q_lv, K_phy = 5, 300, 1, 1, 1
        X_lv = reshape(collect(range(-1.5, 1.5; length = n)), n, q_lv)
        Λ_B = reshape([0.8, -0.5, 0.4, 0.3, -0.6], p, K)
        α = reshape([0.7], q_lv, K)
        Λ_phy = reshape([0.5, 0.4, -0.3, 0.35, 0.45], p, K_phy)
        M = randn(rng, p, p + 2); S = M * M'; Σ_phy = S ./ sqrt.(diag(S) * diag(S)')
        Bphy = (Λ_phy * Λ_phy') .* Σ_phy
        φ = cholesky(Symmetric(Bphy + 1e-6 * I)).L * randn(rng, p)
        Y = zeros(p, n)
        for s in 1:n
            z = X_lv[s, 1] * α[1, 1] + randn(rng)
            Y[:, s] = Λ_B[:, 1] * z .+ φ .+ 0.4 .* randn(rng, p)
        end
        fit = fit_gaussian_gllvm(Y; K = K, X_lv = X_lv, K_phy = K_phy, Σ_phy = Σ_phy,
                                 iterations = 500)
        @test fit.converged
        tbl = extract_lv_effects(fit; type = :axis_effect, method = :wald, Y = Y, X_lv = X_lv)
        @test tbl.estimate == vec(fit.pars.alpha_lv)
        @test tbl.axis == ["LV1"]
        @test tbl.predictor == ["x1"]
        @test tbl.pd_hessian == true
        @test all(isfinite, tbl.std_error) && all(>(0), tbl.std_error)
        @test all(tbl.lower .< tbl.estimate .< tbl.upper)
    end

    @testset "Non-Gaussian families reuse confint_lv_effects likelihood and covariance" begin
        p, n, K, q_lv = 5, 180, 1, 1
        X_lv = reshape(collect(range(-1.2, 1.2; length = n)), n, q_lv)
        Λ = reshape([0.6, -0.45, 0.35, 0.25, -0.2], p, K)
        α = reshape([0.7], q_lv, K)
        ztot(rng) = vec(X_lv * α) .+ randn(rng, n)

        function _check_family_axis(tbl, fit)
            @test propertynames(tbl) == _AXIS_EXPECTED_COLS
            @test tbl.level == ["unit"]
            @test tbl.axis == ["LV1"]
            @test tbl.predictor == ["x1"]
            @test tbl.estimate == vec(fit.alpha_lv)
            @test tbl.rotation_status == ["axis_scale_rotation_dependent"]
            @test tbl.uncertainty_status == ["wald_fixed_hessian_no_ci_validation"]
            @test tbl.conf_level == 0.95
            @test tbl.method == :wald
            @test tbl.pd_hessian == true
            @test all(isfinite, tbl.std_error) && all(>(0), tbl.std_error)
            @test all(tbl.lower .< tbl.estimate .< tbl.upper)
        end

        @testset "Poisson + offset guard" begin
            rng = MersenneTwister(4101)
            β = log.([6.0, 4.0, 8.0, 5.0, 7.0])
            η = β .+ Λ * reshape(ztot(rng), 1, n)
            Y = [rand(rng, Poisson(exp(η[t, s]))) for t in 1:p, s in 1:n]
            fit = fit_poisson_gllvm(Y; K = K, X_lv = X_lv, β_init = β, Λ_init = Λ,
                                    alpha_lv_init = α, iterations = 200, g_tol = 1e-6)
            _check_family_axis(
                extract_lv_effects(fit; type = :axis_effect, method = :wald, Y = Y, X_lv = X_lv),
                fit,
            )
            # Refusal on non-Gaussian :wald_t_unit
            @test_throws ArgumentError extract_lv_effects(fit; type = :axis_effect,
                                                          method = :wald_t_unit, Y = Y, X_lv = X_lv)
            # Offset fit refuses missing offset and succeeds with matching offset
            off = fill(0.4, p, n)
            fit_off = fit_poisson_gllvm(Y; K = K, X_lv = X_lv, offset = off,
                                        β_init = β .- 0.4, Λ_init = Λ, alpha_lv_init = α,
                                        iterations = 200, g_tol = 1e-6)
            @test_throws ArgumentError extract_lv_effects(fit_off; type = :axis_effect,
                                                          method = :wald, Y = Y, X_lv = X_lv)
            _check_family_axis(
                extract_lv_effects(fit_off; type = :axis_effect, method = :wald,
                                   Y = Y, X_lv = X_lv, offset = off),
                fit_off,
            )
        end

        @testset "Binomial + loading_ridge guard" begin
            rng = MersenneTwister(4202)
            β = [-0.6, -0.25, 0.05, 0.35, 0.65]
            η = β .+ Λ * reshape(ztot(rng), 1, n)
            μ = clamp.(GLLVModels.linkinv.(Ref(LogitLink()), η), 1e-4, 1 - 1e-4)
            N = fill(40, p, n)
            Y = [rand(rng, Binomial(N[t, s], μ[t, s])) for t in 1:p, s in 1:n]
            fit = fit_binomial_gllvm(Y; K = K, N = N, link = LogitLink(), X_lv = X_lv,
                                     β_init = β, Λ_init = Λ, alpha_lv_init = α,
                                     iterations = 150, g_tol = 1e-6)
            _check_family_axis(
                extract_lv_effects(fit; type = :axis_effect, method = :wald,
                                   Y = Y, X_lv = X_lv, N = N),
                fit,
            )
            fit_ridge = fit_binomial_gllvm(Y; K = K, N = N, link = LogitLink(), X_lv = X_lv,
                                           loading_ridge = 2.0, β_init = β, Λ_init = Λ,
                                           alpha_lv_init = α, iterations = 100)
            @test_throws ArgumentError extract_lv_effects(fit_ridge; type = :axis_effect,
                                                          method = :wald, Y = Y, X_lv = X_lv, N = N)
        end

        @testset "NB2" begin
            rng = MersenneTwister(4303)
            β = log.([6.0, 4.0, 8.0, 5.0, 7.0]); r = 10.0
            η = β .+ Λ * reshape(ztot(rng), 1, n)
            Y = [rand(rng, NegativeBinomial(r, r / (r + exp(η[t, s])))) for t in 1:p, s in 1:n]
            fit = fit_nb_gllvm(Y; K = K, X_lv = X_lv, β_init = β, Λ_init = Λ,
                               alpha_lv_init = α, r_init = r, iterations = 200, g_tol = 1e-6)
            _check_family_axis(
                extract_lv_effects(fit; type = :axis_effect, method = :wald, Y = Y, X_lv = X_lv),
                fit,
            )
        end

        @testset "Gamma" begin
            rng = MersenneTwister(4404)
            β = log.([2.0, 1.5, 3.0, 2.5, 1.8]); a = 6.0
            η = β .+ Λ * reshape(ztot(rng), 1, n)
            Y = [rand(rng, Gamma(a, exp(η[t, s]) / a)) for t in 1:p, s in 1:n]
            fit = fit_gamma_gllvm(Y; K = K, X_lv = X_lv, β_init = β, Λ_init = Λ,
                                  alpha_lv_init = α, α_init = a, iterations = 200, g_tol = 1e-6)
            _check_family_axis(
                extract_lv_effects(fit; type = :axis_effect, method = :wald, Y = Y, X_lv = X_lv),
                fit,
            )
        end

        @testset "Beta" begin
            rng = MersenneTwister(4505)
            β = [0.3, -0.5, 0.6, -0.2, 0.4]; φ = 15.0
            η = β .+ Λ * reshape(ztot(rng), 1, n)
            μ = 1.0 ./ (1.0 .+ exp.(-η))
            Y = [rand(rng, Beta(μ[t, s] * φ, (1 - μ[t, s]) * φ)) for t in 1:p, s in 1:n]
            fit = fit_beta_gllvm(Y; K = K, X_lv = X_lv, β_init = β, Λ_init = Λ,
                                 alpha_lv_init = α, φ_init = φ, iterations = 200, g_tol = 1e-6)
            _check_family_axis(
                extract_lv_effects(fit; type = :axis_effect, method = :wald, Y = Y, X_lv = X_lv),
                fit,
            )
        end

        @testset "Ordinal" begin
            Random.seed!(20260744)
            pc, nc, Kc, Cc = 2, 60, 1, 4
            Xc = reshape(collect(range(-1.0, 1.0; length = nc)), nc, 1)
            Lc = reshape([0.50, -0.38], pc, Kc)
            ac = reshape([0.55], 1, Kc)
            τc = [-1.1, 0.05, 1.25]
            zc = vec(Xc * ac) .+ randn(nc)
            ηc = Lc * reshape(zc, 1, nc)
            Yc = Matrix{Int}(undef, pc, nc)
            for s in 1:nc, t in 1:pc
                probs = [GLLVModels._ord_prob(c, ηc[t, s], τc, LogitLink()) for c in 1:Cc]
                Yc[t, s] = rand(Categorical(probs ./ sum(probs)))
            end
            fc = fit_ordinal_gllvm(Yc; K = Kc, X_lv = Xc, Λ_init = Lc,
                                   alpha_lv_init = ac, iterations = 500, g_tol = 1e-6)
            @test fc.converged
            _check_family_axis(
                extract_lv_effects(fc; type = :axis_effect, method = :wald, Y = Yc, X_lv = Xc),
                fc,
            )
        end
    end

    @testset "Non-positive-definite Hessian yields NaN uncertainty and explicit status" begin
        G = GLLVModels
        K, q_lv = 2, 2
        # Packed layout [β(3); vec(alpha_lv)(4); pack(Λ)(5)] => alpha_idx = 4:7
        alpha_mat = [0.5 -0.3; 0.25 0.4]
        x = vcat([0.1, 0.2, 0.3], vec(alpha_mat), [0.9, 0.7, 0.4, -0.2, 0.3])
        alpha_idx = 4:7
        m = length(x)

        # Indefinite along beta[1] only (alpha diagonal stays positive): must still refuse covariance.
        H_indef_beta = Matrix(Diagonal(vcat([-4.0], fill(3.0, m - 1))))
        # Indefinite inside the alpha / Lambda block.
        H_indef_alpha = Matrix(Diagonal(fill(3.0, m)))
        H_indef_alpha[4, 4] = 1.0; H_indef_alpha[8, 8] = 1.0
        H_indef_alpha[4, 8] = 3.0; H_indef_alpha[8, 4] = 3.0
        # Negative definite.
        H_negdef = -Matrix(Diagonal(fill(2.0, m)))
        # Singular (zero eigenvalue on alpha[1,1]).
        H_sing = Matrix(Diagonal(fill(3.0, m))); H_sing[4, 4] = 0.0
        # Non-finite entry.
        H_nan = Matrix(Diagonal(fill(3.0, m))); H_nan[1, 1] = NaN

        for H in (H_indef_beta, H_indef_alpha, H_negdef, H_sing, H_nan)
            r = G._lv_axis_wald_from_hessian(H, x, alpha_idx, alpha_mat, K, q_lv, 0.95)
            @test r.pd_hessian == false
            @test r.estimate == vec(alpha_mat)
            @test all(isnan, r.std_error)
            @test all(isnan, r.lower)
            @test all(isnan, r.upper)
            @test r.rotation_status == fill("axis_scale_rotation_dependent", 4)
            @test r.uncertainty_status == fill("non_pd_hessian_no_lv_se", 4)
        end

        # Positive definite Hessian reproduces sqrt.(diag(inv(H))[alpha_idx]) exactly.
        A = [0.2 * sin(i * j) for i in 1:m, j in 1:m]
        H_pd = A * A' + 2.0 * I
        rp = G._lv_axis_wald_from_hessian(H_pd, x, alpha_idx, alpha_mat, K, q_lv, 0.95)
        @test rp.pd_hessian == true
        @test rp.estimate == vec(alpha_mat)
        @test rp.std_error ≈ sqrt.(diag(inv(Symmetric(H_pd)))[alpha_idx]) rtol = 1e-12
        @test all(rp.lower .< rp.estimate .< rp.upper)
        @test rp.uncertainty_status == fill("wald_fixed_hessian_no_ci_validation", 4)

        # Mismatched parameterisation (e.g. sign-flipped alpha_fit vs packed x) throws ArgumentError.
        @test_throws ArgumentError G._lv_axis_wald_from_hessian(
            H_pd, x, alpha_idx, -alpha_mat, K, q_lv, 0.95,
        )
    end

    @testset "Refusals: bootstrap, profile, bad arguments, X + X_lv" begin
        rng = MersenneTwister(99)
        p, n, K = 4, 90, 1
        X_lv = randn(rng, n, 1)
        Y = randn(rng, p, n)
        fit_lv = fit_gaussian_gllvm(Y; K = K, X_lv = X_lv, iterations = 150)
        fit_plain = fit_gaussian_gllvm(Y; K = K, iterations = 150)

        # Bootstrap and profile remain refused for axis_effect.
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect,
                                                      method = :bootstrap, Y = Y, X_lv = X_lv)
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect,
                                                      method = "bootstrap", Y = Y, X_lv = X_lv)
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect,
                                                      method = :profile, Y = Y, X_lv = X_lv)
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect,
                                                      method = "profile", Y = Y, X_lv = X_lv)
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect,
                                                      method = :bogus, Y = Y, X_lv = X_lv)

        # Missing Y or X_lv, invalid conf_level, invalid level, non-X_lv fit.
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect, method = :wald)
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect,
                                                      method = :wald, Y = Y)
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect,
                                                      method = :wald, X_lv = X_lv)
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect,
                                                      method = :wald, Y = Y, X_lv = X_lv,
                                                      conf_level = 0.0)
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect,
                                                      method = :wald, Y = Y, X_lv = X_lv,
                                                      conf_level = 1.0)
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect,
                                                      method = :wald, Y = Y, X_lv = X_lv,
                                                      conf_level = NaN)
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect,
                                                      level = :unit_obs, method = :wald,
                                                      Y = Y, X_lv = X_lv)
        @test_throws ArgumentError extract_lv_effects(fit_plain; type = :axis_effect,
                                                      method = :wald, Y = Y, X_lv = X_lv)
        # Dimension / data mismatches and unsupported offset on GllvmFit.
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect,
                                                      method = :wald, Y = Y,
                                                      X_lv = X_lv[1:(n - 1), :])
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect,
                                                      method = :wald, Y = Y .+ 5.0, X_lv = X_lv)
        @test_throws ArgumentError extract_lv_effects(fit_lv; type = :axis_effect,
                                                      method = :wald, Y = Y, X_lv = X_lv,
                                                      offset = zeros(p, n))

        # Gaussian X + X_lv fit remains refused (no X parameter in confint_lv_effects).
        X_fe = randn(rng, p, n, 1)
        fit_fe = fit_gaussian_gllvm(Y; K = K, X = X_fe, X_lv = X_lv, iterations = 150)
        @test_throws ArgumentError extract_lv_effects(fit_fe; type = :axis_effect,
                                                      method = :wald, Y = Y, X_lv = X_lv)
    end
end
