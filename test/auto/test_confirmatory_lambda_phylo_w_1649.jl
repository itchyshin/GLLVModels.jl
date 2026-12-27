# refs #1649: well-identified and phylogenetic-level confirmatory-loading pins
# against gllvmTMB, the two cells the earlier pins left open.
#
#  1. Phylogenetic level. gllvmTMB's `phylo_latent(species, d = 2, tree = tree)`
#     with `lambda_constraint = list(phy = M)`. GLLVModels has no fitter keyword
#     for a phylogenetic-level constraint: `fit_phylo_latent_gllvm` takes none.
#     What is compared is (a) the public free fit `fit_phylo_latent_gllvm`
#     against R's unconstrained fit, and (b) the package's phylogenetic
#     marginal likelihood `_precision_multivariate_nll`, with the pinned
#     entries held at their R values and the rest optimised on the same packed
#     lower-triangular coordinates, against R's constrained fit (log-likelihood,
#     intercepts, sigma_eps, raw loadings, Sigma_phy, Wald SEs). That is a
#     likelihood-kernel pin. It does not make a constrained phylogenetic fitter
#     a Julia capability.
#  2. Within-unit tier, p = 6, d_W = 2, unique = TRUE at both tiers. The
#     p = 4 fixture was overfilled; here 6*2 - 1 loadings + 6 unique SDs = 17
#     of 21 covariance entries, so raw loadings, varimax rho and Wald SEs are
#     identified.
#
# Fixtures: test/fixtures/gen_confirmatory_lambda_phylo_1649.R and
# gen_confirmatory_lambda_retention_w6_1649.R. Comparator, the scorecard's own:
# |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).
using Test
using GLLVModels
using DelimitedFiles
using LinearAlgebra
using Optim

const _CP_DIR = joinpath(@__DIR__, "..", "fixtures")
const _CP_SHA = "79f276a56ed3c2c48fadc38c96e6e0feb514a668"

function _cp_json(path::AbstractString)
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


_cp_nan(x) = x === nothing ? NaN : Float64(x)

function _cp_matrix(rows)
    p = length(rows)
    K = length(rows[1])
    M = Matrix{Float64}(undef, p, K)
    for i in 1:p, k in 1:K
        M[i, k] = _cp_nan(rows[i][k])
    end
    return M
end

_cp_slack(a, b) = abs(a - b) - (1e-6 + 1e-4 * max(abs(a), abs(b)))
_cp_maxslack(A, B) = maximum(_cp_slack(A[i], B[i]) for i in eachindex(A, B))
_cp_same_pin(a, b) = (isnan(a) && isnan(b)) || a == b

function _cp_align(L, rL)
    L = copy(L)
    for k in 1:size(L, 2)
        free = isfinite.(rL[:, k]) .& (abs.(rL[:, k]) .> 0)
        dot(L[free, k], rL[free, k]) < 0 && (L[:, k] .*= -1)
    end
    return L
end

# ---------------------------------------------------------------------------
# 1. Phylogenetic-level confirmatory loadings.

function _cp_phylo_nll(fit)
    return θ -> GLLVModels._precision_multivariate_nll(fit.response, fit.phy, θ;
        rank = fit.rank, mode = fit.mode, residual_mode = fit.residual_mode,
        species_id = fit.species_id, mean_design = fit.mean_design)
end

# Packed position of Λ[i, k] (i >= k), the layout shared with gllvmTMB.
_cp_packed_index(p, K, i, k) = i == k ? k : GLLVModels._lower_index(p, K, i, k)

# Minimise `nll` over every coordinate except `fixed` (index => value), then
# take Newton steps on the finite-difference Hessian.
function _cp_fit_pinned(nll, θ0::AbstractVector, fixed::Dict{Int, Float64})
    free = setdiff(1:length(θ0), keys(fixed))
    function full(x)
        θ = copy(θ0)
        for (i, v) in fixed
            θ[i] = v
        end
        θ[free] .= x
        return θ
    end
    f = x -> nll(full(x))
    g! = (s, x) -> GLLVModels._pmv_fd_gradient!(s, f, x)
    res = Optim.optimize(f, g!, collect(θ0[free]),
        Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3)),
        Optim.Options(g_tol = 1e-9, iterations = 3000))
    x = collect(Optim.minimizer(res))
    for _ in 1:4
        g = zeros(length(x))
        GLLVModels._pmv_fd_gradient!(g, f, x)
        H = GLLVModels._fd_hessian(f, x)
        F = cholesky(Symmetric(H); check = false)
        issuccess(F) || break
        cand = x .- (F \ g)
        # Accept the step on the gradient, which is what is asserted below. Near the
        # optimum the objective changes by less than its own rounding (about 1e-12 at
        # |f| = 284), so an acceptance test on f is decided by that rounding.
        gc = zeros(length(x))
        GLLVModels._pmv_fd_gradient!(gc, f, cand)
        maximum(abs, gc) < maximum(abs, g) || break
        x = cand
    end
    g = zeros(length(x))
    GLLVModels._pmv_fd_gradient!(g, f, x)
    H = GLLVModels._fd_hessian(f, x)
    return (θ = full(x), free = free, nll = f(x), grad = maximum(abs, g),
            cov = inv(Symmetric(H)))
end

@testset "phylogenetic-level confirmatory loadings vs gllvmTMB" begin
    fx = _cp_json(joinpath(_CP_DIR, "confirmatory_lambda_phylo_1649.json"))
    @test fx["provenance"]["gllvmtmb_commit"] == _CP_SHA
    Y = readdlm(joinpath(_CP_DIR, "confirmatory_lambda_phylo_1649_Y.csv"), ',', Float64)
    sp = vec(readdlm(joinpath(_CP_DIR, "confirmatory_lambda_phylo_1649_species.csv"), ',', String))
    p, K, q = 6, 2, 6
    R0, R1 = fx["free"], fx["confirmatory"]
    M = _cp_matrix(fx["constraint"])
    @test count(==(0.0), M) == 4 && count(isnan, M) == p * K - 4
    @test R1["n_free_theta_rr_phy"] == 7 && R0["n_free_theta_rr_phy"] == 11

    # (a) The public free fit against R's unconstrained phylo_latent fit.
    fit = fit_phylo_latent_gllvm(Y, sp; d = K, tree = fx["newick"],
                                 species_levels = String.(fx["species_levels"]))
    @test fit.converged
    @test _cp_slack(fit.loglik, Float64(R0["loglik"])) <= 0
    @test _cp_slack(sqrt(fit.residual_variance[1]), Float64(R0["sigma_eps"])) <= 0
    @test _cp_maxslack(fit.beta, Float64.(R0["beta"])) <= 0
    rL0 = _cp_matrix(R0["lambda"])
    L0 = _cp_align(fit.loading, rL0)
    @test _cp_maxslack(L0, rL0) <= 0
    @test _cp_maxslack(fit.loading * fit.loading', _cp_matrix(R0["sigma_phy"])) <= 0

    # (b) Raw Wald SEs of the free fit, from the observed information of the
    # package's own objective at its optimum.
    nll = _cp_phylo_nll(fit)
    free_fit = _cp_fit_pinned(nll, fit.parameters, Dict{Int, Float64}())
    @test _cp_slack(-free_fit.nll, Float64(R0["loglik"])) <= 0
    rse0 = [_cp_nan(z) for z in R0["packed_se"]]
    se0 = sqrt.(diag(free_fit.cov))[q .+ (1:length(rse0))]
    @test _cp_maxslack(se0, rse0) <= 0

    # (c) The confirmatory model: R's M pins four lower-triangle entries.
    pins = Dict{Int, Float64}()
    for i in 1:p, k in 1:K
        i >= k && !isnan(M[i, k]) && (pins[q + _cp_packed_index(p, K, i, k)] = M[i, k])
    end
    @test length(pins) == 4
    start = copy(fit.parameters)
    for (i, v) in pins
        start[i] = v
    end
    cfit = _cp_fit_pinned(nll, start, pins)
    @test cfit.grad <= 1e-6
    ll_c = -cfit.nll
    @test _cp_slack(ll_c, Float64(R1["loglik"])) <= 0
    @test _cp_slack(exp(cfit.θ[end]), Float64(R1["sigma_eps"])) <= 0
    @test _cp_maxslack(cfit.θ[1:q], Float64.(R1["beta"])) <= 0
    rL1 = _cp_matrix(R1["lambda"])
    Lc = GLLVModels.unpack_lambda(cfit.θ[q .+ (1:GLLVModels.rr_theta_len(p, K))], p, K)
    @test all(Lc[i, k] == 0.0 for i in 1:p, k in 1:K if !isnan(M[i, k]) && i >= k)
    Lc = _cp_align(Lc, rL1)
    @test _cp_maxslack(Lc, rL1) <= 0
    @test _cp_maxslack(Lc * Lc', _cp_matrix(R1["sigma_phy"])) <= 0
    rse1 = [_cp_nan(z) for z in R1["packed_se"]]
    Hfree = [i for i in cfit.free if i > q && i <= q + length(rse1)]
    se1 = fill(NaN, length(rse1))
    sd_all = Dict(zip(cfit.free, sqrt.(diag(cfit.cov))))
    for i in Hfree
        se1[i - q] = sd_all[i]
    end
    @test all(isnan(se1[i]) == isnan(rse1[i]) for i in eachindex(se1))
    keep = findall(!isnan, rse1)
    @test _cp_maxslack(se1[keep], rse1[keep]) <= 0

    # The likelihood-ratio statistic of the four pins, on both engines.
    lr_r = 2 * (Float64(R0["loglik"]) - Float64(R1["loglik"]))
    @test _cp_slack(2 * (fit.loglik - ll_c), lr_r) <= 0

    # Kernel check, no optimiser: the package objective evaluated at R's own
    # constrained estimates returns R's log-likelihood.
    θR = vcat(Float64.(R1["beta"]), Float64.(R1["packed_theta"]), log(Float64(R1["sigma_eps"])))
    @test _cp_slack(-nll(θR), Float64(R1["loglik"])) <= 0
end

# ---------------------------------------------------------------------------
# 2. Within-unit tier, p = 6, d_B = 1, d_W = 2, unique = TRUE at both tiers.
#
# Reference values. gllvmTMB's nlminb stops at rel.tol = 1e-8 with the TMB
# gradient near 1e-2, which leaves the as-fitted R estimates a few 1e-5 from
# the optimum. The generator therefore also records the same quantities at
# parameters polished by Newton steps on R's own objective ("polished", gradient
# below 1e-6). Fit-level numbers are compared with the polished block; masks,
# notes and the profile table are R's own function output, as fitted.
@testset "well-identified within-unit tier (p = 6) vs gllvmTMB" begin
    fx = _cp_json(joinpath(_CP_DIR, "confirmatory_lambda_retention_w6_1649.json"))
    @test fx["provenance"]["gllvmtmb_commit"] == _CP_SHA
    @test fx["provenance"]["gllvmtmb_version"] == "0.9.1"
    Y = readdlm(joinpath(_CP_DIR, "confirmatory_lambda_retention_w6_1649_Y.csv"), ',', Float64)
    individual = vec(readdlm(
        joinpath(_CP_DIR, "confirmatory_lambda_retention_w6_1649_individual.csv"), ',', Int))
    p = size(Y, 1)
    P = fx["polished"]
    @test P["max_grad_polished"] < 1e-6
    # Identified: loadings 11 (p*d - d(d-1)/2 for d_W = 2) plus the within-unit
    # diagonal 6, against p(p+1)/2 = 21 covariance entries.
    @test (6 * 2 - 1) + 6 < p * (p + 1) ÷ 2

    fit = fit_twolevel_gaussian(Y, individual; K_B = 1, K_W = 2)
    @test fit.converged
    @test _cp_slack(fit.loglik, Float64(P["loglik"])) <= 0
    @test _cp_slack(fit.loglik, Float64(fx["loglik"])) <= 0

    rLB = _cp_matrix(P["unit"]["lambda"])
    rLW = _cp_matrix(P["unit_obs"]["lambda"])
    sdB = Float64.(P["sd_B"])
    sdW = Float64.(P["sd_W"])
    LB = _cp_align(fit.Λ_B, rLB)
    LW = _cp_align(fit.Λ_W, rLW)
    @test _cp_maxslack(LB, rLB) <= 0
    @test _cp_maxslack(LW, rLW) <= 0
    @test _cp_maxslack(fit.Σ_B, rLB * rLB' + Diagonal(sdB .^ 2)) <= 0
    @test _cp_maxslack(fit.Σ_W, rLW * rLW' + Diagonal(sdW .^ 2)) <= 0

    # Unit tier (d = 1): standardized loading, delta-method SE, salience.
    nu = GLLVModels._slc_twolevel_wald(fit, Y, individual, 0.30, :unit)
    rho_u = copy(nu.rho)
    rrho_u = _cp_matrix(P["unit"]["wald_rho"])
    dot(rho_u, rrho_u) < 0 && (rho_u .*= -1)
    @test _cp_maxslack(rho_u, rrho_u) <= 0
    @test _cp_maxslack(nu.se, _cp_matrix(P["unit"]["wald_se"])) <= 0
    @test _cp_maxslack(nu.prob, _cp_matrix(P["unit"]["salience"])) <= 0
    @test all(>(0.001), nu.se)   # no boundary row: every SE is a real number

    # Within-unit tier (d = 2): varimax rho, Wald rho and SE, salience.
    nw = GLLVModels._slc_twolevel_wald(fit, Y, individual, 0.30, :unit_obs)
    @test _cp_maxslack(nw.rho, _cp_matrix(P["unit_obs"]["wald_rho"])) <= 0
    @test _cp_maxslack(nw.se, _cp_matrix(P["unit_obs"]["wald_se"])) <= 0
    @test _cp_maxslack(nw.prob, _cp_matrix(P["unit_obs"]["salience"])) <= 0
    @test all(>(0.001), nw.se)
    Tw = GLLVModels._slc_ordered_varimax(fit.Λ_W)[2]
    rho_v = (fit.Λ_W * Tw) ./ sqrt.(diag(fit.Σ_W))
    rrho_v = _cp_matrix(P["unit_obs"]["varimax_rho"])
    for k in 1:2
        dot(rho_v[:, k], rrho_v[:, k]) < 0 && (rho_v[:, k] .*= -1)
    end
    @test _cp_maxslack(rho_v, rrho_v) <= 0

    # Notes, pin counts and masks of the three conventions, both tiers. The
    # unit profile note differs from R's only in its tested/skipped counts
    # (see the profile block below); its pins and mask are compared.
    for (lv, key) in ((:unit, "unit"), (:unit_obs, "unit_obs"))
        K = lv === :unit ? 1 : 2
        for conv in ("varimax_threshold", "wald_retention", "profile_retention")
            sug = suggest_lambda_constraint(fit; level = lv, convention = conv,
                                            y = Y, individual = individual)
            R = fx[key][conv]
            @test sug.convention == R["convention"]
            @test sug.d == R["d"]
            @test sug.n_pins == R["n_pins"]
            RM = _cp_matrix(R["constraint"])
            @test all(_cp_same_pin(sug.constraint[i, k], RM[i, k]) for i in 1:p, k in 1:K)
            (lv === :unit && conv == "profile_retention") || @test sug.note == R["note"]
        end
    end
    @test fx["unit_obs"]["varimax_threshold"]["n_pins"] == 5

    # Profile table. Unit: R's own table skipped cell (6,1) on an iteration
    # limit ("convergence 1") of its jittered default start. The same refit
    # under the baseline control converges (profile_retry_baseline_control),
    # and Julia's LR agrees with that value. Within-unit: both engines skip
    # exactly (1,1). Trait 1 then loads on neither factor, the lower-triangular
    # convention no longer fixes the rotation of the other five traits, and the
    # information matrix is singular (R: pdHess FALSE; Julia: smallest
    # eigenvalue -3e-7 against a largest of 490).
    pu = GLLVModels._slc_twolevel_profile(fit, Y, individual, 0.90, :unit)
    ru = fx["unit"]
    rLRu = _cp_matrix(ru["profile_lr"])
    @test ru["profile_skip_reasons"] == ["(6,1) convergence 1"]
    @test pu.n_tested == 6 && pu.n_skipped == 0
    both = findall(isfinite, rLRu)
    @test length(both) == 5
    @test all(isfinite, pu.LR[both])
    @test _cp_maxslack(pu.LR[both], rLRu[both]) <= 0
    retry = ru["profile_retry_baseline_control"]["(6,1)"]
    @test retry["converged"] === true
    @test _cp_slack(pu.LR[6], Float64(retry["lr"])) <= 0

    pw = GLLVModels._slc_twolevel_profile(fit, Y, individual, 0.90, :unit_obs)
    rw = fx["unit_obs"]
    rLRw = _cp_matrix(rw["profile_lr"])
    @test rw["profile_skip_reasons"] == ["(1,1) pdHess FALSE"]
    @test pw.n_tested == rw["profile_n_tested"] && pw.n_skipped == rw["profile_n_skipped"]
    @test all(isnan(pw.LR[i, k]) == isnan(rLRw[i, k]) for i in 1:p, k in 1:2)
    fw = findall(isfinite, rLRw)
    @test _cp_maxslack(pw.LR[fw], rLRw[fw]) <= 0
    # Cell-by-cell seeding of R's refits gives the same skip sets.
    @test rw["profile_n_skipped_cellseed"] == rw["profile_n_skipped"]
    @test ru["profile_n_skipped_cellseed"] == ru["profile_n_skipped"]

    # The varimax mask refit with the within-unit pins held at 0.
    vw = suggest_lambda_constraint(fit; level = :unit_obs, convention = :varimax_threshold)
    pinned = fit_twolevel_gaussian(Y, individual; K_B = 1, K_W = 2,
                                   lambda_constraint_W = vw.constraint)
    @test pinned.converged
    @test _cp_slack(pinned.loglik, Float64(fx["pinned_loglik"])) <= 0
    @test all(abs(pinned.Λ_W[i, k]) <= 1e-8
              for i in 1:p, k in 1:2 if vw.constraint[i, k] == 0.0)
end
