# refs #1649: retention beyond the ordinary unit, unique = FALSE Gaussian fit.
#
# Formula checks that do not need the R fixture:
#   * the unique diagonal is in the standardisation denominator
#   * a has_diag unit fit uses extract_Sigma(level = :unit), which is
#     ΛΛ' + diag(σ²_B)
#   * a within-unit block at level = :unit_obs uses Λ_W Λ_W' and not the
#     GllvmFit extract_Sigma total (that one adds σ²_eps)
#   * a TwoLevelFit at unit_obs uses extract_Sigma, and
#     fit_twolevel_gaussian holds lambda_constraint_W
#   * a phylogenetic block is refused
#
# The numeric gllvmTMB comparison, when the fixture is present, is the
# second testset. Comparator: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).
using Test
using GLLVModels
using DelimitedFiles
using LinearAlgebra
using Random

const _CLX_DIR = joinpath(@__DIR__, "..", "fixtures")

@testset "retention scope beyond ordinary unit" begin
    Λ = [1.0 0.2; 0.4 -0.8; -0.3 0.5]
    ψ = [0.25, 0.36, 0.16]
    T = Matrix{Float64}(I, 2, 2)
    rho_u = GLLVModels._slc_rho_from_lambda(Λ, ψ, T)
    den = sqrt.(diag(Λ * Λ') .+ ψ)
    @test rho_u ≈ (Λ * T) ./ den
    rho_0 = GLLVModels._slc_rho_from_lambda(Λ, nothing, T)
    @test maximum(abs.(rho_u .- rho_0)) > 0.05

    Random.seed!(164941)
    p, n = 4, 24
    Λtrue = [1.0 0.2; 0.3 0.9; -0.6 0.4; 0.2 -0.7]
    ψtrue = [0.5, 0.4, 0.6, 0.45]
    Yd = Λtrue * randn(2, n) .+ sqrt.(ψtrue) .* randn(p, n)
    fit_d = fit_gaussian_gllvm(Yd; K = 2, has_diag = true)
    @test fit_d.converged
    sug_d = suggest_lambda_constraint(fit_d; convention = :varimax_threshold, threshold = 0.30)
    Td = GLLVModels._slc_ordered_varimax(fit_d.pars.Λ)[2]
    den_d = sqrt.(diag(extract_Sigma(fit_d; level = :unit, part = :total).Sigma))
    rho_d = (fit_d.pars.Λ * Td) ./ den_d
    @test all(isfinite, den_d)
    @test all((abs(rho_d[i, k]) < 0.30) == (sug_d.constraint[i, k] == 0.0)
              for i in 1:p, k in 1:2)
    @test all((abs(rho_d[i, k]) >= 0.30) == isnan(sug_d.constraint[i, k])
              for i in 1:p, k in 1:2)

    Random.seed!(164942)
    Yw = Λtrue * randn(2, n) .+ 0.5 .* randn(p, n)
    fit_w = fit_gaussian_gllvm(Yw; K = 1, K_W = 2)
    @test fit_w.converged
    sug_w = suggest_lambda_constraint(fit_w; level = :unit_obs,
                                      convention = :varimax_threshold, threshold = 0.30)
    Tw = GLLVModels._slc_ordered_varimax(fit_w.pars.Λ_W)[2]
    den_w = sqrt.(diag(fit_w.pars.Λ_W * fit_w.pars.Λ_W'))
    den_ext = sqrt.(diag(extract_Sigma(fit_w; level = :unit_obs, part = :total).Sigma))
    @test maximum(abs.(den_w .- den_ext)) > 1e-2
    rho_w = (fit_w.pars.Λ_W * Tw) ./ den_w
    @test all((abs(rho_w[i, k]) < 0.30) == (sug_w.constraint[i, k] == 0.0)
              for i in 1:p, k in 1:2)

    Random.seed!(164943)
    n_unit, n_rep = 8, 4
    n_obs = n_unit * n_rep
    individual = repeat(1:n_unit, inner = n_rep)
    LB = reshape([0.9, 0.4, -0.5], 3, 1)
    LW = [0.8 0.1; 0.2 0.7; -0.4 0.5]
    zB = randn(n_unit)
    zW = randn(2, n_obs)
    Y2 = LB * reshape(zB[individual], 1, n_obs) .+ LW * zW .+
         0.3 .* randn(3, n_obs)
    fit2 = fit_twolevel_gaussian(Y2, individual; K_B = 1, K_W = 2)
    @test fit2.converged
    # Whether this draw's Hessian is positive definite flips with the BLAS
    # (a smallest eigenvalue around 1e-9 to 1e-15). A non-PD Hessian returns
    # NaN entries and hessian_pd = false instead of throwing. A PD Hessian
    # returns the usual Wald suggestion. The scaffolds are requested by name.
    cmp2 = suggest_lambda_constraints(fit2; y = Y2, individual = individual)
    wald2 = cmp2.suggestions["wald_retention"]
    if hasproperty(wald2, :hessian_pd) && wald2.hessian_pd === false
        @test all(isnan, wald2.constraint)
        @test wald2.n_pins == 0
        @test occursin("hessian_pd = false", wald2.note)
    else
        @test wald2.n_pins == count(x -> x == 0.0, wald2.constraint)
    end
    blank = @test_logs (:warn, GLLVModels._SLC_WALD_NONPD_NOTE) GLLVModels._slc_wald_nonpd(
        fill(NaN, 2, 1), 1, :unit)
    @test blank.hessian_pd === false
    @test blank.n_pins == 0 && all(isnan, blank.constraint)
    @test blank.note == GLLVModels._SLC_WALD_NONPD_NOTE
    @test GLLVModels._slc_free_hessian_pd([1.0 0.0; 0.0 -1.0]) == false
    @test GLLVModels._slc_free_hessian_pd([400.0 0.0; 0.0 -1e-7]) == true
    scaffolds = suggest_lambda_constraints(fit2;
        methods = ("lower_triangular", "pin_top_one", "none"))
    @test [row.method for row in scaffolds.summary] ==
          ["lower_triangular", "pin_top_one", "none"]
    @test scaffolds.recommended_method == "lower_triangular"
    sug2 = suggest_lambda_constraint(fit2; level = :unit_obs,
                                     convention = :varimax_threshold, threshold = 0.30)
    Σw = extract_Sigma(fit2; level = :unit_obs, part = :total).Sigma
    T2 = GLLVModels._slc_ordered_varimax(fit2.Λ_W)[2]
    rho2 = (fit2.Λ_W * T2) ./ sqrt.(diag(Σw))
    @test all((abs(rho2[i, k]) < 0.30) == (sug2.constraint[i, k] == 0.0)
              for i in 1:3, k in 1:2)
    @test occursin("lambda_constraint_W", sug2.usage_hint)
    v1 = suggest_lambda_constraint(fit2; level = :unit, convention = :varimax_threshold)
    @test v1.n_pins == 0 && all(isnan, v1.constraint)
    # The gllvmTMB fixture is the positive-definite Wald case. This draw is
    # only a formula check for the within-unit pin.
    pinned = fit_twolevel_gaussian(Y2, individual; K_B = 1, K_W = 2,
                                   lambda_constraint_W = sug2.constraint)
    @test pinned.converged
    for i in 1:3, k in 1:2
        sug2.constraint[i, k] == 0.0 || continue
        @test abs(pinned.Λ_W[i, k]) <= 1e-8
    end
    bad = fill(NaN, 3, 2)
    bad[1, 2] = 1.0
    @test_throws ArgumentError fit_twolevel_gaussian(
        Y2, individual; K_B = 1, K_W = 2, lambda_constraint_W = bad)

    Σphy = Matrix{Float64}(I, 3, 3)
    Yp = randn(3, 8)
    fit_p = fit_gaussian_gllvm(Yp; K = 1, has_phy_unique = true, Σ_phy = Σphy)
    @test_throws ArgumentError suggest_lambda_constraint(
        fit_p; convention = :varimax_threshold)
end
