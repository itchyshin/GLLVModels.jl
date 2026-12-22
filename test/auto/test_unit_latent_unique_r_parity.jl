using Test
using GLLVModels
using LinearAlgebra
using DelimitedFiles
using TOML

# R parity for the replicated unit-tier Gaussian latent + unique fitter (refs #1649).
#
# Scorecard rows: str_latent_unique_unit_gaussian (fit against fit), and
# str_dep_unit_gaussian, str_indep_unit_gaussian (likelihood at R's estimates,
# because Julia has no fitter for those two).
#
# Fixture: test/fixtures/parity_unit_latent_unique. The data sets have an interior
# optimum (unit unique SDs of 0.38 or more, positive definite Hessian), unlike the
# scorecard `gauss_rep` data, whose generator has no unit unique variance.
# `gen_unit_latent_unique_r.R` holds the generator, the seeds, and the gllvmTMB
# calls. `r_reference.toml` holds what gllvmTMB 0.8.0 returned.

const _ULU_RP_DIR = joinpath(@__DIR__, "..", "fixtures", "parity_unit_latent_unique")
const _ULU_RP_REF = TOML.parsefile(joinpath(_ULU_RP_DIR, "r_reference.toml"))

# Scorecard rules. Coefficients, SEs, covariance entries and dispersions use the
# first. logLik uses the second (both sides are exact Gaussian marginals).
_ulu_rp_close(a::Real, b::Real) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
_ulu_rp_close_ll(a::Real, b::Real) = abs(a - b) <= 1e-6 + 1e-6 * max(abs(a), abs(b))
_ulu_rp_allclose(a, b) = size(a) == size(b) && all(_ulu_rp_close.(a, b))

_ulu_rp_vec(x) = Float64[Float64(v) for v in x]
_ulu_rp_mat(x) = permutedims(reduce(hcat, [_ulu_rp_vec(row) for row in x]))

function _ulu_rp_data(case)
    raw, header = readdlm(joinpath(_ULU_RP_DIR, case["data"]), ','; header = true)
    names = vec(String.(header))
    ycols = findall(n -> occursin(r"^y[0-9]+$", n), names)
    Y = permutedims(Float64.(raw[:, ycols]))             # p × n_obs
    unit = Int.(raw[:, findfirst(==("unit"), names)])
    X = case["has_x1"] ? reshape(Float64.(raw[:, findfirst(==("x1"), names)]), :, 1) : nothing
    return Y, unit, X
end

# Map a gllvmTMB parameter block (b_fix, theta_rr_B, theta_diag_B, log_sigma_eps)
# to the arguments of unit_latent_unique_marginal_loglik. b_fix holds the p trait
# intercepts, then the p trait slopes on x1 when the case has a covariate.
function _ulu_rp_r_point(case, prefix)
    p, K = case["p"], case["K"]
    b = _ulu_rp_vec(case[prefix * "b_fix"])
    intercepts = b[1:p]
    beta = case["has_x1"] ? reshape(b[(p + 1):(2p)], p, 1) : nothing
    Lambda = GLLVModels.unpack_lambda(_ulu_rp_vec(case[prefix * "theta_rr_B"]), p, K)
    d_B = exp.(_ulu_rp_vec(case[prefix * "theta_diag_B"]))
    sigma_eps = exp(Float64(case[prefix * "log_sigma_eps"]))
    return intercepts, beta, Lambda, d_B, sigma_eps
end

@testset "unit latent unique Gaussian: R parity (gllvmTMB 0.8.0)" begin
    @test _ULU_RP_REF["gllvmTMB_version"] == "0.8.0"

    # k1s mixes single-row units with replicated ones.
    @test _ULU_RP_REF["k1s"]["n_single_row_units"] > 0

    for id in ("k1", "k1x", "k2", "k1s")
        case = _ULU_RP_REF[id]
        p, K = case["p"], case["K"]
        Y, unit, X = _ulu_rp_data(case)
        @test size(Y) == (p, case["n_obs"])
        @test length(unique(unit)) == case["n_units"]

        @testset "$id: same likelihood as the TMB objective" begin
            # The optimum, the Newton-polished optimum, and three points away from
            # it. Agreement away from the optimum shows the same model and the same
            # constants, not only the same maximiser.
            for prefix in ("default_", "polished_", "probe1_", "probe2_", "probe3_")
                intercepts, beta, Lambda, d_B, sigma_eps = _ulu_rp_r_point(case, prefix)
                ll = unit_latent_unique_marginal_loglik(Y, unit, intercepts, Lambda, d_B,
                    sigma_eps; X, beta)
                @test _ulu_rp_close_ll(ll, Float64(case[prefix * "loglik"]))
            end
        end

        @testset "$id: fit against the gllvmTMB fit" begin
            # The R side is an interior maximum: optimiser converged, the Hessian is
            # positive definite, and jittered restarts return the same logLik.
            @test case["opt_convergence"] == 0
            @test case["polished_hessian_min_eigenvalue"] > 0
            @test minimum(_ulu_rp_vec(case["sd_B_report"])) > 0.3
            @test all(ll -> _ulu_rp_close_ll(ll, Float64(case["polished_loglik"])),
                _ulu_rp_vec(case["restart_loglik"]))

            fit = fit_latent_unique_unit_gaussian(Y, unit; K = K, X = X)
            @test fit.converged
            @test fit.n_units == case["n_units"]
            @test fit.n_obs == case["n_obs"]
            @test dof(fit) == Int(case["df"])

            # logLik.
            @test _ulu_rp_close_ll(fit.loglik, Float64(case["loglik"]))

            # Fixed effects and their standard errors (tidy(fit) in R).
            r_fixed = _ulu_rp_vec(case["fixed_estimate"])
            r_fixed_se = _ulu_rp_vec(case["fixed_se"])
            jl_fixed = vcat(fit.intercepts, vec(fit.beta))
            nfix = length(jl_fixed)
            @test length(r_fixed) == nfix
            @test _ulu_rp_allclose(jl_fixed, r_fixed)
            se = stderror(fit)
            @test _ulu_rp_allclose(se[1:nfix], r_fixed_se)

            # Rotation-invariant covariance: Lambda Lambda' + Psi, each part, and the sum.
            S_total = _ulu_rp_mat(case["Sigma_B_total"])
            S_shared = _ulu_rp_mat(case["Sigma_B_shared"])
            @test _ulu_rp_allclose(fit.Sigma_B, S_total)
            @test _ulu_rp_allclose(fit.Lambda_B * fit.Lambda_B', S_shared)
            @test _ulu_rp_allclose(diag(fit.Psi_B), _ulu_rp_vec(case["psi_B"]))
            @test _ulu_rp_allclose(fit.d_B, _ulu_rp_vec(case["sd_B_report"]))

            # Residual SD and residual variance.
            @test _ulu_rp_close(fit.sigma_eps, Float64(case["sigma_eps"]))
            @test _ulu_rp_close(fit.sigma_eps^2, Float64(case["sigma_eps"])^2)

            # Standard errors of every packed parameter against TMB::sdreport. Both
            # sides use the same coordinates: raw lower-triangular loadings, log unique
            # SDs, log residual SD. A column sign flip leaves a loading SE unchanged.
            rr = GLLVModels.rr_theta_len(p, K)
            @test length(se) == nfix + rr + p + 1
            @test _ulu_rp_allclose(se[(nfix + 1):(nfix + rr)],
                _ulu_rp_vec(case["default_se_theta_rr_B"]))
            @test _ulu_rp_allclose(se[(nfix + rr + 1):(nfix + rr + p)],
                _ulu_rp_vec(case["default_se_theta_diag_B"]))
            @test _ulu_rp_close(se[end], Float64(case["default_se_log_sigma_eps"]))
            @test _ulu_rp_allclose(log.(fit.d_B), _ulu_rp_vec(case["default_theta_diag_B"]))
            @test _ulu_rp_close(log(fit.sigma_eps), Float64(case["default_log_sigma_eps"]))

            # Against the Newton-polished TMB optimum (gradient below 1e-11) the two
            # maximisers are the same point, far inside the scorecard rule.
            @test abs(fit.loglik - Float64(case["polished_loglik"])) < 1e-8
            _, _, Lambda_R, d_R, sigma_R = _ulu_rp_r_point(case, "polished_")
            b_R = _ulu_rp_vec(case["polished_b_fix"])
            @test maximum(abs, jl_fixed .- b_R) < 1e-6
            @test maximum(abs, fit.Lambda_B * fit.Lambda_B' .- Lambda_R * Lambda_R') < 1e-6
            @test maximum(abs, fit.d_B .- d_R) < 1e-6
            @test abs(fit.sigma_eps - sigma_R) < 1e-6
            se_R = vcat(_ulu_rp_vec(case["polished_se_b_fix"]),
                _ulu_rp_vec(case["polished_se_theta_rr_B"]),
                _ulu_rp_vec(case["polished_se_theta_diag_B"]),
                Float64(case["polished_se_log_sigma_eps"]))
            @test _ulu_rp_allclose(se, se_R)
        end
    end

    @testset "dep and indep unit tiers: likelihood at R's estimates" begin
        case = _ULU_RP_REF["k1"]
        p = case["p"]
        Y, unit, _ = _ulu_rp_data(case)
        # dep(0 + trait | unit): unstructured Sigma_B. Its Cholesky factor is a
        # p × p lower-triangular Lambda with no unique part.
        dep = _ULU_RP_REF["k1_dep"]
        S_dep = _ulu_rp_mat(dep["Sigma_B_total"])
        L_dep = Matrix(cholesky(Symmetric(S_dep)).L)
        ll_dep = unit_latent_unique_marginal_loglik(Y, unit,
            _ulu_rp_vec(dep["fixed_estimate"]), L_dep, zeros(p), Float64(dep["sigma_eps"]))
        @test _ulu_rp_close_ll(ll_dep, Float64(dep["loglik"]))
        # indep(0 + trait | unit): diagonal Sigma_B, no loadings.
        ind = _ULU_RP_REF["k1_indep"]
        S_ind = _ulu_rp_mat(ind["Sigma_B_total"])
        @test S_ind == Diagonal(diag(S_ind))
        ll_ind = unit_latent_unique_marginal_loglik(Y, unit,
            _ulu_rp_vec(ind["fixed_estimate"]), zeros(p, 0), sqrt.(diag(S_ind)),
            Float64(ind["sigma_eps"]))
        @test _ulu_rp_close_ll(ll_ind, Float64(ind["loglik"]))
        # Nesting on the same data: indep ≤ latent + unique ≤ dep.
        @test Float64(ind["loglik"]) < Float64(case["loglik"]) < Float64(dep["loglik"])
    end
end
