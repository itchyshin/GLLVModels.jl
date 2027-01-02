# Issue #1497: communality, extract_communality, correlation, extract_correlations,
# sigma_y_site, and link_residual for NBGroupedFit and NBGroupedCovFit.
using Test, GLLVModels, Random, Distributions, LinearAlgebra

@testset "#1497 NBGroupedFit known-parameter latent extractors" begin
    rng = MersenneTwister(1497)
    p, K, n = 6, 2, 40
    β = [0.6, 0.2, -0.3, 0.4, 0.1, -0.2]
    Λ = [0.7  0.0;
         0.5  0.4;
        -0.4  0.6;
         0.3 -0.5;
         0.6  0.2;
        -0.2 -0.3]
    group = [2, 1, 2, 1, 3, 3]          # unsorted species -> group map
    r_group = [0.8, 4.0, 25.0]          # distinct overdispersions across groups
    Z = randn(rng, K, n)
    η = β .+ Λ * Z
    Y = [rand(rng, NegativeBinomial(r_group[group[t]],
                                    r_group[group[t]] / (r_group[group[t]] + exp(η[t, s]))))
         for t in 1:p, s in 1:n]

    fit = NBGroupedFit(β, Λ, r_group, group, LogLink(), 0.0, true, 0)

    expected_lr = [GLLVModels.trigamma(r_group[group[t]]) for t in 1:p]
    ΛΛt = Λ * Λ'
    expected_Σ = ΛΛt + Diagonal(expected_lr)
    expected_Σ = (expected_Σ + expected_Σ') ./ 2
    expected_c = [ΛΛt[t, t] / expected_Σ[t, t] for t in 1:p]
    expected_R = [expected_Σ[i, j] / sqrt(expected_Σ[i, i] * expected_Σ[j, j])
                  for i in 1:p, j in 1:p]

    lr = link_residual(fit, Y)
    Σ = sigma_y_site(fit, Y)
    c = communality(fit, Y)
    ec = extract_communality(fit, Y)
    R = correlation(fit, Y)
    eR = extract_correlations(fit, Y)

    @test length(lr) == p && all(isfinite, lr) && all(>(0), lr)
    @test lr ≈ expected_lr rtol = 1e-12
    @test lr[1] == lr[3] && lr[2] == lr[4] && lr[5] == lr[6]
    @test lr[1] != lr[2] && lr[2] != lr[5]

    @test size(Σ) == (p, p) && all(isfinite, Σ)
    @test Σ ≈ Σ' atol = 1e-12
    @test Σ ≈ expected_Σ rtol = 1e-12

    @test length(c) == p && all(isfinite, c)
    @test all(0.0 .<= c .<= 1.0)
    @test c ≈ expected_c rtol = 1e-12
    @test ec == c

    @test size(R) == (p, p) && all(isfinite, R)
    @test R ≈ R' atol = 1e-12
    @test all(isapprox.(diag(R), 1.0; atol = 1e-12))
    @test all(-1.0 .<= R .<= 1.0)
    @test R ≈ expected_R rtol = 1e-12
    @test eR == R

    # Mask and missing-carrying Y support (NB2-log link residual is mean-free)
    M = trues(p, n)
    M[1, 1:8] .= false
    M[4, 15:25] .= false
    Ym = Matrix{Union{Missing, Int}}(Y)
    Ym[.!M] .= missing

    @test link_residual(fit, Y; mask = M) ≈ expected_lr rtol = 1e-12
    @test communality(fit, Y; mask = M) ≈ expected_c rtol = 1e-12
    @test extract_communality(fit, Y; mask = M) ≈ expected_c rtol = 1e-12
    @test correlation(fit, Y; mask = M) ≈ expected_R rtol = 1e-12
    @test extract_correlations(fit, Y; mask = M) ≈ expected_R rtol = 1e-12

    @test communality(fit, Ym) ≈ expected_c rtol = 1e-12
    @test extract_communality(fit, Ym) ≈ expected_c rtol = 1e-12
    @test correlation(fit, Ym) ≈ expected_R rtol = 1e-12
    @test extract_correlations(fit, Ym) ≈ expected_R rtol = 1e-12
    @test communality(fit, Ym; mask = M) ≈ expected_c rtol = 1e-12

    # Error handling: bad mask or mismatched Y dimensions or unsupported link
    Mbad = copy(M); Mbad[1, 1] = true
    @test_throws ArgumentError communality(fit, Ym; mask = Mbad)
    @test_throws DimensionMismatch communality(fit, Y; mask = trues(p + 1, n))
    @test_throws DimensionMismatch correlation(fit, Y[1:(p - 1), :])

    fit_badlink = NBGroupedFit(β, Λ, r_group, group, IdentityLink(), 0.0, true, 0)
    @test_throws ArgumentError communality(fit_badlink, Y)
    @test_throws ArgumentError correlation(fit_badlink, Y)

    # Edge cases: K = 0 and a zero-loadings species
    fit0 = NBGroupedFit(β, zeros(p, 0), r_group, group, LogLink(), 0.0, true, 0)
    @test communality(fit0, Y) == zeros(p)
    @test extract_communality(fit0, Y) == zeros(p)
    @test correlation(fit0, Y) ≈ Matrix{Float64}(I, p, p) atol = 1e-12

    Λz = copy(Λ); Λz[1, :] .= 0.0
    fitz = NBGroupedFit(β, Λz, r_group, group, LogLink(), 0.0, true, 0)
    cz = communality(fitz, Y)
    Rz = correlation(fitz, Y)
    @test cz[1] == 0.0 && all(0.0 .< cz[2:end] .< 1.0)
    @test Rz[1, 1] ≈ 1.0 && all(isapprox.(Rz[1, 2:end], 0.0; atol = 1e-12))
end

@testset "#1497 NBGroupedFit exact and fitted consistency with NBFit" begin
    rng = MersenneTwister(14971)
    p, K, n = 5, 1, 100
    β_true = [0.8, 0.4, 0.1, 0.5, 0.2]
    Λ_true = reshape([0.8, -0.6, 0.7, -0.5, 0.6], p, K)
    r_true = 2.0
    z = randn(rng, K, n)
    η = β_true .+ Λ_true * z
    Y = [rand(rng, NegativeBinomial(r_true, r_true / (r_true + exp(η[t, s]))))
         for t in 1:p, s in 1:n]

    # Exact identity at shared parameters (1 group == scalar r NBFit)
    f_nb_exact = NBFit(β_true, Λ_true, r_true, LogLink(), 0.0, true, 0)
    f_grp_exact = NBGroupedFit(β_true, Λ_true, [r_true], ones(Int, p), LogLink(), 0.0, true, 0)
    @test link_residual(f_grp_exact, Y) ≈ link_residual(f_nb_exact, Y) rtol = 1e-12
    @test sigma_y_site(f_grp_exact, Y) ≈ sigma_y_site(f_nb_exact, Y) rtol = 1e-12
    @test communality(f_grp_exact, Y) ≈ communality(f_nb_exact, Y) rtol = 1e-12
    @test extract_communality(f_grp_exact, Y) ≈ extract_communality(f_nb_exact, Y) rtol = 1e-12
    @test correlation(f_grp_exact, Y) ≈ correlation(f_nb_exact, Y) rtol = 1e-12
    @test extract_correlations(f_grp_exact, Y) ≈ extract_correlations(f_nb_exact, Y) rtol = 1e-12

    # Fitted via fit_gllvm(..., disp_group = :species)
    f_sp = fit_gllvm(Y; family = NegativeBinomial(), K = 1, disp_group = :species)
    @test f_sp isa NBGroupedFit
    c_sp = communality(f_sp, Y)
    ec_sp = extract_communality(f_sp, Y)
    R_sp = correlation(f_sp, Y)
    eR_sp = extract_correlations(f_sp, Y)
    @test length(c_sp) == p && all(isfinite, c_sp) && all(0.0 .<= c_sp .<= 1.0)
    @test ec_sp == c_sp
    @test size(R_sp) == (p, p) && all(isfinite, R_sp)
    @test R_sp ≈ R_sp' atol = 1e-12
    @test all(isapprox.(diag(R_sp), 1.0; atol = 1e-12))
    @test all(-1.0 .<= R_sp .<= 1.0)
    @test eR_sp == R_sp

    # correlation(fit, Y) includes the link-implicit residual, unlike getResidualCor(fit)
    R_res = getResidualCor(f_sp)
    @test maximum(abs, R_sp - R_res) > 1e-3

    # Fitted single-group NBGroupedFit matches NBFit from fit_nb_gllvm
    f_one = fit_nb_gllvm_grouped(Y; K = 1, group = ones(Int, p))
    f_nb = fit_nb_gllvm(Y; K = 1)
    @test f_one isa NBGroupedFit && f_nb isa NBFit
    @test link_residual(f_one, Y) ≈ link_residual(f_nb, Y) rtol = 1e-2
    @test sigma_y_site(f_one, Y) ≈ sigma_y_site(f_nb, Y) atol = 2e-2
    @test communality(f_one, Y) ≈ communality(f_nb, Y) atol = 1e-2
    @test extract_communality(f_one, Y) ≈ extract_communality(f_nb, Y) atol = 1e-2
    @test correlation(f_one, Y) ≈ correlation(f_nb, Y) atol = 1e-2
    @test extract_correlations(f_one, Y) ≈ extract_correlations(f_nb, Y) atol = 1e-2
end

@testset "#1497 NBGroupedCovFit latent extractors" begin
    rng = MersenneTwister(14972)
    p, K, n, q = 5, 1, 80, 2
    β = [0.7, 0.3, 0.1, 0.5, -0.1]
    γ = [0.4, -0.3]
    Λ = reshape([0.7, -0.5, 0.6, 0.4, -0.6], p, K)
    group = [2, 1, 2, 1, 2]
    r_group = [1.2, 6.0]
    X = randn(rng, p, n, q)
    z = randn(rng, K, n)
    η = [β[t] + γ[1] * X[t, s, 1] + γ[2] * X[t, s, 2] + Λ[t, 1] * z[1, s]
         for t in 1:p, s in 1:n]
    Y = [rand(rng, NegativeBinomial(r_group[group[t]],
                                    r_group[group[t]] / (r_group[group[t]] + exp(η[t, s]))))
         for t in 1:p, s in 1:n]

    # Known-parameter check (2-arg, keyword X, and 3-arg positional X)
    fcov_known = NBGroupedCovFit(β, γ, fill(false, q), Λ, r_group, group, LogLink(), 0.0, true, 0)
    expected_lr = [GLLVModels.trigamma(r_group[group[t]]) for t in 1:p]
    ΛΛt = Λ * Λ'
    expected_Σ = ΛΛt + Diagonal(expected_lr)
    expected_c = [ΛΛt[t, t] / expected_Σ[t, t] for t in 1:p]
    expected_R = [expected_Σ[i, j] / sqrt(expected_Σ[i, i] * expected_Σ[j, j])
                  for i in 1:p, j in 1:p]

    M = trues(p, n); M[2, 1:10] .= false
    for (c, ec, R, eR) in (
        (communality(fcov_known, Y), extract_communality(fcov_known, Y),
         correlation(fcov_known, Y), extract_correlations(fcov_known, Y)),
        (communality(fcov_known, Y; X = X, mask = M),
         extract_communality(fcov_known, Y; X = X, mask = M),
         correlation(fcov_known, Y; X = X, mask = M),
         extract_correlations(fcov_known, Y; X = X, mask = M)),
        (communality(fcov_known, Y, X; mask = M),
         extract_communality(fcov_known, Y, X; mask = M),
         correlation(fcov_known, Y, X; mask = M),
         extract_correlations(fcov_known, Y, X; mask = M)),
    )
        @test length(c) == p && all(isfinite, c) && all(0.0 .<= c .<= 1.0)
        @test c ≈ expected_c rtol = 1e-12
        @test ec == c
        @test size(R) == (p, p) && all(isfinite, R)
        @test R ≈ R' atol = 1e-12
        @test all(isapprox.(diag(R), 1.0; atol = 1e-12))
        @test all(-1.0 .<= R .<= 1.0)
        @test R ≈ expected_R rtol = 1e-12
        @test eR == R
    end
    @test_throws DimensionMismatch communality(fcov_known, Y; X = zeros(p, n, q + 1))
    @test_throws DimensionMismatch correlation(fcov_known, Y, zeros(p, n + 1, q))

    # Fitted NBGroupedCovFit via fit_nb_gllvm_grouped_cov
    fcov = fit_nb_gllvm_grouped_cov(Y; X = X, K = 1, group = group)
    @test fcov isa NBGroupedCovFit
    c_fit = communality(fcov, Y)
    R_fit = correlation(fcov, Y)
    @test length(c_fit) == p && all(isfinite, c_fit) && all(0.0 .<= c_fit .<= 1.0)
    @test extract_communality(fcov, Y) == c_fit
    @test extract_communality(fcov, Y; X = X) == c_fit
    @test extract_communality(fcov, Y, X) == c_fit
    @test size(R_fit) == (p, p) && all(isfinite, R_fit)
    @test R_fit ≈ R_fit' atol = 1e-12
    @test all(isapprox.(diag(R_fit), 1.0; atol = 1e-12))
    @test all(-1.0 .<= R_fit .<= 1.0)
    @test extract_correlations(fcov, Y) == R_fit
    @test extract_correlations(fcov, Y; X = X) == R_fit
    @test extract_correlations(fcov, Y, X) == R_fit
end
