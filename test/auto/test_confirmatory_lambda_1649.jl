# refs #1649: confirmatory_lambda / suggest_lambda_constraint(s) against gllvmTMB.
#
# The matrix builders are checked against confirmatory_lambda_1649.json, which
# test/fixtures/gen_confirmatory_lambda_1649.R wrote from gllvmTMB's own
# functions (free cells are JSON null, stored here as NaN). The same file pins
# a constrained Gaussian fit: value ~ 0 + trait + latent(0 + trait | unit,
# d = 2, unique = FALSE), family gaussian, REML false. Julia fits the
# trait-mean-centred responses with fit_gaussian_gllvm(...; lambda_constraint = M).
#
# Comparator, the scorecard's own: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).
using Test
using GLLVModels
using DelimitedFiles
using LinearAlgebra

const _CL_DIR = joinpath(@__DIR__, "..", "fixtures")

# ASCII JSON (jsonlite pretty output). Enough for this fixture: objects,
# arrays, strings, numbers, true/false/null.
function _cl_json(path::AbstractString)
    s = read(path, String)
    i = Ref(1)
    n = ncodeunits(s)
    skip() = while i[] <= n && codeunit(s, i[]) in UInt8.((UInt8(' '), UInt8('\n'), UInt8('\r'), UInt8('\t')))
        i[] += 1
    end
    function parse_string()
        i[] += 1
        buf = UInt8[]
        while true
            c = codeunit(s, i[])
            i[] += 1
            c == UInt8('"') && break
            if c == UInt8('\\')
                e = codeunit(s, i[])
                i[] += 1
                push!(buf, e == UInt8('n') ? UInt8('\n') :
                           e == UInt8('t') ? UInt8('\t') : e)
            else
                push!(buf, c)
            end
        end
        return String(buf)
    end
    function parse_number()
        j = i[]
        while i[] <= n && codeunit(s, i[]) in UInt8.(collect("-0123456789.eE+"))
            i[] += 1
        end
        return parse(Float64, s[j:i[] - 1])
    end
    function parse_value()
        skip()
        c = codeunit(s, i[])
        if c == UInt8('{')
            i[] += 1
            obj = Dict{String, Any}()
            skip()
            if codeunit(s, i[]) == UInt8('}')
                i[] += 1
                return obj
            end
            while true
                skip()
                key = parse_string()
                skip()
                codeunit(s, i[]) == UInt8(':') || error("JSON: expected ':'")
                i[] += 1
                obj[key] = parse_value()
                skip()
                sep = codeunit(s, i[])
                i[] += 1
                sep == UInt8('}') && break
                sep == UInt8(',') || error("JSON: expected ',' or '}'")
            end
            return obj
        elseif c == UInt8('[')
            i[] += 1
            arr = Any[]
            skip()
            if codeunit(s, i[]) == UInt8(']')
                i[] += 1
                return arr
            end
            while true
                push!(arr, parse_value())
                skip()
                sep = codeunit(s, i[])
                i[] += 1
                sep == UInt8(']') && break
                sep == UInt8(',') || error("JSON: expected ',' or ']'")
            end
            return arr
        elseif c == UInt8('"')
            return parse_string()
        elseif c == UInt8('t')
            i[] += 4
            return true
        elseif c == UInt8('f')
            i[] += 5
            return false
        elseif c == UInt8('n')
            i[] += 4
            return nothing
        else
            return parse_number()
        end
    end
    return parse_value()
end

_cl_nan(x) = x === nothing ? NaN : Float64(x)

function _cl_matrix(rows)
    p = length(rows)
    K = length(rows[1])
    M = Matrix{Float64}(undef, p, K)
    for i in 1:p, k in 1:K
        M[i, k] = _cl_nan(rows[i][k])
    end
    return M
end

_cl_same_pin(a, b) = (isnan(a) && isnan(b)) || a == b

# gllvmTMB 0.9.1's suggest_lambda_constraints() default is
# c("varimax_threshold", "wald_retention") at threshold 0.30 and
# retention_prob 0.90. The fixture stored those two conventions at those
# defaults, so a default Julia call is the same comparison.
function _cl_assert_r_default(cmp, block)
    @test [row.method for row in cmp.summary] ==
          ["varimax_threshold", "wald_retention"]
    @test cmp.recommended_method == "wald_retention"
    for key in ("varimax_threshold", "wald_retention")
        sug = cmp.suggestions[key]
        R = block[key]
        @test sug.convention == R["convention"]
        @test sug.d == R["d"]
        @test sug.n_pins == R["n_pins"]
        @test sug.note == R["note"]
        RM = _cl_matrix(R["constraint"])
        @test size(sug.constraint) == size(RM)
        @test all(_cl_same_pin(sug.constraint[i], RM[i])
                  for i in eachindex(sug.constraint, RM))
    end
end

function _cl_within(a, b)
    return abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
end

@testset "confirmatory_lambda matches gllvmTMB's matrix" begin
    fx = _cl_json(joinpath(_CL_DIR, "confirmatory_lambda_1649.json"))
    species = String.(fx["species"])
    group = String.(fx["group"])
    M = confirmatory_lambda(species, group, 2; loads_on = (A = 1, B = 2))
    R = _cl_matrix(fx["constraint"])
    @test size(M) == size(R)
    @test all(_cl_same_pin(M[i, k], R[i, k]) for i in 1:6, k in 1:2)

    # R anchors = NULL on the documented 10-species example (checked against
    # gllvmTMB confirmatory_lambda at the fixture commit).
    species10 = vcat(string.("A_", 1:3), string.("B_", 1:3), string.("C_", 1:4))
    group10 = vcat(fill("A", 3), fill("B", 3), fill("C", 4))
    auto = confirmatory_lambda(species10, group10, 2; loads_on = (A = 1, B = 2), anchors = nothing)
    @test auto[1, 1] == 1 && auto[1, 2] == 0
    @test isnan(auto[2, 1]) && auto[2, 2] == 0
    @test isnan(auto[3, 1]) && auto[3, 2] == 0
    @test auto[4, 1] == 0 && auto[4, 2] == 1
    @test auto[5, 1] == 0 && isnan(auto[5, 2])
    @test all(isnan, auto[7:10, :])

    both = confirmatory_lambda(species10, group10, 2; loads_on = (A = [1, 2], B = 2))
    @test all(isnan, both[1:3, :])
    @test all(==(0.0), both[4:6, 1]) && all(isnan, both[4:6, 2])

    @test_throws ArgumentError confirmatory_lambda(
        species10, group10, 2; loads_on = (A = 1, B = 2), anchors = ["A_1", "A_1"])
    @test_throws ArgumentError confirmatory_lambda(
        ["a", "a"], ["A", "B"], 1; loads_on = (A = 1,))
    @test_throws ArgumentError confirmatory_lambda(
        ["a"], ["A"], 0; loads_on = (A = 1,))
    @test_throws ArgumentError confirmatory_lambda(
        ["a", "b"], ["A", "B"], 1; loads_on = (A = 2,))
    @test_logs (:warn, r"Group \"Z\" has no matching species") confirmatory_lambda(
        ["a"], ["A"], 1; loads_on = (Z = 1,))
end

@testset "suggest_lambda_constraint scaffolds match gllvmTMB" begin
    fx = _cl_json(joinpath(_CL_DIR, "confirmatory_lambda_1649.json"))
    species = String.(fx["species"])
    for key in ("lower_triangular", "pin_top_one", "none")
        sug = suggest_lambda_constraint(species, 2; convention = key)
        R = fx["suggest"][key]
        @test sug.convention == R["convention"]
        @test sug.d == R["d"]
        @test sug.n_pins == R["n_pins"]
        @test sug.note == R["note"]
        RM = _cl_matrix(R["constraint"])
        @test all(_cl_same_pin(sug.constraint[i, k], RM[i, k]) for i in 1:6, k in 1:2)
    end
    one = suggest_lambda_constraint(["only"], 1; convention = :lower_triangular)
    @test one.n_pins == 0 && all(isnan, one.constraint)
    @test_throws ArgumentError suggest_lambda_constraint(species, 2; convention = :varimax_threshold)
    @test_throws ArgumentError suggest_lambda_constraint(species, 2; convention = :wald_retention)
    @test_throws ArgumentError suggest_lambda_constraint(species, 2; convention = :profile_retention)
    @test_throws ArgumentError suggest_lambda_constraint(species, 7)
    cmp = suggest_lambda_constraints(species, 2)
    @test cmp.recommended_method == "lower_triangular"
    @test cmp.recommended.n_pins == 1
    @test [row.method for row in cmp.summary] ==
          ["lower_triangular", "pin_top_one", "none"]
    @test cmp.summary[1].decision_basis == "rotation convention"
    @test cmp.summary[1].cost == "no refit"
    @test_throws ArgumentError suggest_lambda_constraints(species, 2; methods = String[])
    @test_throws ArgumentError suggest_lambda_constraints(
        species, 2; methods = ["not_a_convention"])
end

@testset "constrained Gaussian fit vs gllvmTMB (miss_confirmatory_lambda)" begin
    fx = _cl_json(joinpath(_CL_DIR, "confirmatory_lambda_1649.json"))
    @test fx["provenance"]["gllvmtmb_commit"] == "79f276a56ed3c2c48fadc38c96e6e0feb514a668"
    @test fx["converged"] && fx["pd_hessian"]
    species = String.(fx["species"])
    group = String.(fx["group"])
    Y = readdlm(joinpath(_CL_DIR, "confirmatory_lambda_1649_Y.csv"), ',', Float64)
    p, n = size(Y)
    @test (p, n) == (Int(fx["provenance"]["p"]), Int(fx["provenance"]["n"]))
    Yc = Y .- sum(Y; dims = 2) ./ n
    M = confirmatory_lambda(species, group, 2; loads_on = (A = 1, B = 2))
    fit = fit_gaussian_gllvm(Yc; K = 2, lambda_constraint = M)
    @test fit.converged
    rL = _cl_matrix(fx["lambda"])
    rse = _cl_matrix(fx["se"])
    @test fit.pars.Λ[M .== 0] == rL[M .== 0]   # pinned zeros, exact
    # Column signs are not identified by zero pins. Align each Julia column to R
    # before comparing the free loadings; ΛΛ' + σ²I does not need that.
    L = copy(fit.pars.Λ)
    for k in 1:2
        free = isnan.(M[:, k])
        dot(L[free, k], rL[free, k]) < 0 && (L[:, k] .*= -1)
    end
    σ = fit.pars.σ_eps
    rσ = Float64(fx["sigma_eps"])
    Σ = L * L' + σ^2 * I
    rΣ = rL * rL' + rσ^2 * I
    # Worst slack against |a-b| <= 1e-6 + 1e-4*max(|a|,|b|). Negative means inside.
    _slack(a, b) = abs(a - b) - (1e-6 + 1e-4 * max(abs(a), abs(b)))
    cov_slack = maximum(_slack(Σ[i, j], rΣ[i, j]) for i in 1:p, j in 1:p)
    ll_slack = _slack(fit.logLik, Float64(fx["loglik"]))
    sig_slack = _slack(σ, rσ)
    load_slack = maximum(_slack(L[i, k], rL[i, k]) for i in 1:p, k in 1:2)
    @test cov_slack <= 0
    @test ll_slack <= 0
    @test sig_slack <= 0
    @test load_slack <= 0
    rows = loading_ci(fit, Yc; method = :wald, loading_scale = :raw)
    @test length(rows) == p * 2
    se = [rows[(k - 1) * p + i].se for i in 1:p, k in 1:2]
    se_slack = maximum(_slack(se[i, k], rse[i, k]) for i in 1:p, k in 1:2)
    @test se_slack <= 0
    sug = suggest_lambda_constraint(fit; trait_names = species, convention = :lower_triangular)
    @test sug.d == 2 && size(sug.constraint) == (p, 2) && sug.n_pins == 1
end

# Centre traits the same way the constrained pin does: one complete row per
# unit, so the trait-mean MLE is the sample mean and the centred Gaussian
# marginal matches gllvmTMB's intercept model.
function _cl_centre(Y)
    return Y .- sum(Y; dims = 2) ./ size(Y, 2)
end

function _cl_slack(a, b)
    return abs(a - b) - (1e-6 + 1e-4 * max(abs(a), abs(b)))
end

function _cl_maxslack(A, B)
    return maximum(_cl_slack(A[i], B[i]) for i in eachindex(A, B))
end

@testset "retention conventions vs gllvmTMB (miss_confirmatory_lambda)" begin
    fx = _cl_json(joinpath(_CL_DIR, "confirmatory_lambda_retention_1649.json"))
    @test fx["provenance"]["gllvmtmb_commit"] == "79f276a56ed3c2c48fadc38c96e6e0feb514a668"
    block = fx["d2"]
    species = String.(block["species"])
    Y = _cl_centre(readdlm(joinpath(_CL_DIR, "confirmatory_lambda_1649_Y.csv"), ',', Float64))
    fit = fit_gaussian_gllvm(Y; K = 2)
    @test fit.converged
    @test _cl_slack(fit.logLik, Float64(block["loglik"])) <= 0
    @test _cl_slack(fit.pars.σ_eps, Float64(block["sigma_eps"])) <= 0
    rL = _cl_matrix(block["lambda"])
    L = copy(fit.pars.Λ)
    for k in 1:2
        dot(L[:, k], rL[:, k]) < 0 && (L[:, k] .*= -1)
    end
    @test _cl_maxslack(L, rL) <= 0

    # Default methods on a fit: gllvmTMB 0.9.1's
    # c("varimax_threshold", "wald_retention"). The stored blocks are that
    # default call's output (threshold 0.30, retention_prob 0.90).
    default_cmp = suggest_lambda_constraints(fit; y = Y, trait_names = species)
    _cl_assert_r_default(default_cmp, block)

    for key in ("varimax_threshold", "wald_retention", "profile_retention")
        sug = suggest_lambda_constraint(fit; convention = key, y = Y, trait_names = species)
        R = block[key]
        @test sug.convention == R["convention"]
        @test sug.d == R["d"]
        @test sug.n_pins == R["n_pins"]
        @test sug.note == R["note"]
        RM = _cl_matrix(R["constraint"])
        @test all(_cl_same_pin(sug.constraint[i, k], RM[i, k])
                  for i in 1:6, k in 1:2)
    end

    rho = GLLVModels._slc_rho_rotated(
        fit.pars.θ_packed, GLLVModels._derived_spec(fit),
        GLLVModels._slc_ordered_varimax(fit.pars.Λ)[2])
    @test _cl_maxslack(rho, _cl_matrix(block["varimax_rho"])) <= 0
    wald = GLLVModels._slc_wald_numbers(fit, Y, 0.30)
    @test _cl_maxslack(wald.rho, _cl_matrix(block["wald_rho"])) <= 0
    @test _cl_maxslack(wald.se, _cl_matrix(block["wald_se"])) <= 0
    @test _cl_maxslack(wald.prob, _cl_matrix(block["salience"])) <= 0
    prof = GLLVModels._slc_profile_numbers(fit, Y, 0.90)
    @test prof.n_tested == block["profile_n_tested"]
    @test prof.n_skipped == block["profile_n_skipped"]
    rLR = _cl_matrix(block["profile_lr"])
    @test all(isnan(prof.LR[i, k]) == isnan(rLR[i, k]) for i in 1:6, k in 1:2)
    finite = findall(isfinite, rLR)
    @test _cl_maxslack(prof.LR[finite], rLR[finite]) <= 0

    cmp = suggest_lambda_constraints(
        fit; methods = ("varimax_threshold", "wald_retention"), y = Y)
    @test cmp.recommended_method == "wald_retention"
    @test cmp.summary[1].decision_basis == "standardized varimax point threshold"
    @test cmp.summary[2].cost == "no refit; needs PD Hessian"

    # K = 1: varimax pins nothing; wald is the unrotated salience filter.
    b1 = fx["d1"]
    Y1 = _cl_centre(_cl_matrix(b1["responses"]))
    fit1 = fit_gaussian_gllvm(Y1; K = 1)
    @test fit1.converged
    @test _cl_slack(fit1.logLik, Float64(b1["loglik"])) <= 0
    v1 = suggest_lambda_constraint(fit1; convention = :varimax_threshold)
    @test v1.n_pins == 0 && all(isnan, v1.constraint)
    @test v1.note == b1["varimax_threshold"]["note"]
    w1 = suggest_lambda_constraint(fit1; convention = :wald_retention, y = Y1)
    @test w1.note == b1["wald_retention"]["note"]
    @test w1.n_pins == b1["wald_retention"]["n_pins"]
    @test all(_cl_same_pin(w1.constraint[i, 1], _cl_matrix(b1["wald_retention"]["constraint"])[i, 1])
              for i in 1:3)
    d1_default = suggest_lambda_constraints(fit1; y = Y1)
    _cl_assert_r_default(d1_default, b1)
    p1 = suggest_lambda_constraint(fit1; convention = :profile_retention, y = Y1)
    @test p1.note == b1["profile_retention"]["note"]
    @test all(_cl_same_pin(p1.constraint[i, 1], _cl_matrix(b1["profile_retention"]["constraint"])[i, 1])
              for i in 1:3)
    wald1 = GLLVModels._slc_wald_numbers(fit1, Y1, 0.30)
    # K = 1 has no upper-triangle pin, so the column sign is free. Salience
    # depends on |rho|; the reported rho is aligned to the fixture's sign.
    rrho1 = _cl_matrix(b1["wald_rho"])
    rho1 = copy(wald1.rho)
    dot(rho1, rrho1) < 0 && (rho1 .*= -1)
    @test _cl_maxslack(rho1, rrho1) <= 0
    @test _cl_maxslack(wald1.se, _cl_matrix(b1["wald_se"])) <= 0
    @test _cl_maxslack(wald1.prob, _cl_matrix(b1["salience"])) <= 0

    @test_throws ArgumentError suggest_lambda_constraint(
        fit; convention = :varimax_threshold, threshold = 1.5)
    @test_throws ArgumentError suggest_lambda_constraint(
        fit; convention = :profile_retention, level = :unit_obs, y = Y)
end

# Repeated-measures Gaussian, unique = TRUE at both tiers. The response CSV
# is traits × observations. gllvmTMB auto-suppresses sigma_eps; the tier
# total is ΛΛ' + diag(sd^2). Two quantities are recorded and not asserted:
# the unit-level standardized SE and salience of trait 2 (both engines put
# them on a boundary row whose loading carries essentially all of that
# trait's variance; R's SE is 2.7e-4 and Julia's is 4.6e-7), and the
# within-unit raw loadings, varimax rho, and Wald SEs. At d = 2 and p = 4
# the loading-plus-unique parameter count exceeds the unstructured
# covariance, so those pieces trade off while Σ and the log-likelihood stay
# inside the comparator. Profile cells where the two PD checks disagree are
# not asserted either; the cells both engines completed are.
@testset "two-level unique=TRUE retention vs gllvmTMB" begin
    fx = _cl_json(joinpath(_CL_DIR, "confirmatory_lambda_retention_extend_1649.json"))
    @test fx["provenance"]["gllvmtmb_commit"] == "79f276a56ed3c2c48fadc38c96e6e0feb514a668"
    Y = readdlm(joinpath(_CL_DIR, "confirmatory_lambda_retention_extend_1649_Y.csv"), ',', Float64)
    individual = vec(readdlm(
        joinpath(_CL_DIR, "confirmatory_lambda_retention_extend_1649_individual.csv"), ',', Int))
    fit = fit_twolevel_gaussian(Y, individual; K_B = 1, K_W = 2)
    @test fit.converged
    @test _cl_slack(fit.loglik, Float64(fx["loglik"])) <= 0

    function tier_sigma(block, sd_key)
        L = _cl_matrix(block["lambda"])
        sd = Float64.(fx[sd_key])
        return L * L' + Diagonal(sd .^ 2)
    end
    @test _cl_maxslack(fit.Σ_B, tier_sigma(fx["unit"], "sd_B")) <= 0
    @test _cl_maxslack(fit.Σ_W, tier_sigma(fx["unit_obs"], "sd_W")) <= 0

    rLB = _cl_matrix(fx["unit"]["lambda"])
    LB = copy(fit.Λ_B)
    dot(LB, rLB) < 0 && (LB .*= -1)
    @test _cl_maxslack(LB, rLB) <= 0

    # Default level is :unit, so this is R's suggest_lambda_constraints(fit)
    # at the unit tier (threshold 0.30, retention_prob 0.90).
    default_cmp = suggest_lambda_constraints(fit; y = Y, individual = individual)
    _cl_assert_r_default(default_cmp, fx["unit"])

    vu = suggest_lambda_constraint(fit; level = :unit, convention = :varimax_threshold)
    @test vu.note == fx["unit"]["varimax_threshold"]["note"]
    @test vu.n_pins == 0 && all(isnan, vu.constraint)

    wu = suggest_lambda_constraint(fit; level = :unit, convention = :wald_retention,
                                   y = Y, individual = individual)
    @test wu.note == fx["unit"]["wald_retention"]["note"]
    @test wu.n_pins == 0 && all(isnan, wu.constraint)
    nu = GLLVModels._slc_twolevel_wald(fit, Y, individual, 0.30, :unit)
    rrho = _cl_matrix(fx["unit"]["wald_rho"])
    rho = copy(nu.rho)
    dot(rho, rrho) < 0 && (rho .*= -1)
    @test _cl_maxslack(rho, rrho) <= 0
    # Trait 2 is the boundary row described above.
    keep = [1, 3, 4]
    @test _cl_maxslack(nu.se[keep], _cl_matrix(fx["unit"]["wald_se"])[keep]) <= 0
    @test _cl_maxslack(nu.prob[keep], _cl_matrix(fx["unit"]["salience"])[keep]) <= 0

    pu = suggest_lambda_constraint(fit; level = :unit, convention = :profile_retention,
                                   y = Y, individual = individual)
    @test pu.n_pins == 0
    lru = GLLVModels._slc_twolevel_profile(fit, Y, individual, 0.90, :unit)
    rLRu = _cl_matrix(fx["unit"]["profile_lr"])
    # gllvmTMB skips a refit when nlminb has not converged or pdHess is false.
    # On this fixture that is one cell, and a raw Cholesky assigns the failure
    # to different cells as the BLAS changes: the free Hessian's smallest
    # eigenvalue is about 1e-8 against a leading eigenvalue of a few hundred.
    # The repeated-measures screen treats curvature below 1e-8 times that
    # scale as numerical zero, so all four lower-triangular refits are kept.
    # The three ratios R recorded stay inside the comparator. The cell R left
    # NA is the stationary ratio below; it is still above the chi^2_1 cutoff,
    # so the entry stays free and the pin matches R.
    @test lru.n_tested == 4 && lru.n_skipped == 0
    @test all(isfinite, lru.LR)
    finite_u = findall(isfinite, rLRu)
    @test _cl_maxslack(lru.LR[finite_u], rLRu[finite_u]) <= 0
    @test _cl_slack(lru.LR[1], 20.963949230992398) <= 0
    @test occursin("chi^2_1 critical = 2.706", pu.note)
    @test occursin("Tested 4 entries; 0 skipped", pu.note)
    @test occursin("pinned 0 entries", pu.note)

    vw = suggest_lambda_constraint(fit; level = :unit_obs, convention = :varimax_threshold,
                                   threshold = 0.30)
    Rw = fx["unit_obs"]["varimax_threshold"]
    @test vw.note == Rw["note"]
    @test vw.n_pins == Rw["n_pins"]
    RM = _cl_matrix(Rw["constraint"])
    @test all(_cl_same_pin(vw.constraint[i, k], RM[i, k]) for i in 1:4, k in 1:2)

    # Both engines completed these within-unit profile cells. (1,1) and (3,1)
    # are finite in R and skipped here; (4,2) is the other way round.
    lrw = GLLVModels._slc_twolevel_profile(fit, Y, individual, 0.90, :unit_obs)
    rLRw = _cl_matrix(fx["unit_obs"]["profile_lr"])
    overlap = CartesianIndex.([(2, 1), (2, 2), (3, 2), (4, 1)])
    @test all(isfinite(lrw.LR[ij]) && isfinite(rLRw[ij]) for ij in overlap)
    @test _cl_maxslack(lrw.LR[overlap], rLRw[overlap]) <= 0
    pw = suggest_lambda_constraint(fit; level = :unit_obs, convention = :profile_retention,
                                   y = Y, individual = individual)
    @test pw.n_pins == 0

    pinned = fit_twolevel_gaussian(Y, individual; K_B = 1, K_W = 2,
                                   lambda_constraint_W = vw.constraint)
    @test pinned.converged
    @test _cl_slack(pinned.loglik, Float64(fx["pinned_loglik"])) <= 0
    for i in 1:4, k in 1:2
        vw.constraint[i, k] == 0.0 || continue
        @test abs(pinned.Λ_W[i, k]) <= 1e-8
    end
end
