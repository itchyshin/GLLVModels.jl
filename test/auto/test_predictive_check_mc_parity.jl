using GLLVModels, Test, Random, Statistics

# ext_predictive_check: distribution-level parity of predictive_check against
# gllvmTMB 0.8.0 simulate(). Random streams differ between R and Julia, so this
# does not compare draws. It compares what the draws are meant to estimate.
#
# Setup (fixtures/predictive_check_mc_parity, see PROVENANCE.md): one Poisson data
# set, p = 4 traits, n = 80 units, one loadings-only latent factor. Both packages
# fit it; R then draws 10 seeds x 200 replicate data sets (new latent scores per
# replicate) and records, for each trait and each statistic (mean, sd,
# zero_fraction over units), the mean and SD of the statistic over the 200
# replicates, and the two-sided p-value of the observed statistic. Julia does the
# same with predictive_check, rng = MersenneTwister(1000 + seed).
#
# Rule (12 trait x statistic cells; each is averaged over the 10 seeds, 2000
# replicates per side):
#   1. location: |mean_J - mean_R| <= 0.15 * sdbar, sdbar = average per-replicate
#      SD of the statistic (R and Julia). Under no difference the noise is
#      sqrt(2/2000) = 0.032 sdbar, so 0.15 is about 4.7 noise SDs.
#   2. spread: the ratio of average per-replicate SDs, Julia over R, is within 0.10
#      of 1. The noise is about 0.022, so 0.10 is about 4.5 noise SDs.
#   3. p-value: the seed-averaged p-values differ by at most 0.15 (noise about 0.03;
#      a p-value from 200 replicates is coarse, so this check is the weakest of the three).
#   4. observed statistics equal R's, and fitted beta and diag(Lambda Lambda^T) are
#      within 1e-4 of R's (they enter the simulator, so a fit gap would show up as 1).
# The limits 0.15, 0.10 and 0.15 are hand-chosen and provisional. They give a
# resolution of about 0.15 simulated SD, which is about 1.5% of the mean of a
# trait here. False alarm is small (36 checks at about 4.5 SD, p-value check at about 5 SD) but not zero, and
# it depends on the draws: a change to the RNG stream, to simulate or to the fit
# redraws them. If this fails, rerun with more Julia seeds before calling it a
# regression.
# The fixture is only as old as gllvmTMB 0.8.0; to regenerate see PROVENANCE.md.
#
# What this does NOT cover (do not promote the scorecard row beyond this):
#   - Poisson with one loadings-only factor only. No mask, N, X_lv or offset path;
#     a bug confined to the mask path would not be caught here.
#   - R's default condition_on_RE = TRUE is not tested, only condition_on_RE = FALSE.
#   - The p-value is a regression guard, not an independent parity check: R's
#     predictive_check returns plot objects, so the fixture p-value is computed in
#     make_r_reference.R with the same two-sided formula as the Julia code. The
#     check is still sensitive to a wrong formula (dropping the factor 2 fails it)
#     but is weak against small errors.
#   - Most of the work is done by simulate(); predictive_check wraps it.

const _PPC_FIX = normpath(joinpath(@__DIR__, "..", "fixtures", "predictive_check_mc_parity"))
const _PPC_SEEDS = 1:10
const _PPC_NSIM = 200
const _PPC_STATS = (mean = Statistics.mean, sd = Statistics.std,
                    zero_fraction = x -> Statistics.mean(==(0), x))

function _ppc_csv(name)
    lines = filter(!isempty, readlines(joinpath(_PPC_FIX, name)))
    return [split(l, ',') for l in lines[2:end]]
end

function _ppc_load()
    ylines = filter(!isempty, readlines(joinpath(_PPC_FIX, "y_poisson.csv")))
    Y = Matrix{Int}(reduce(hcat, [parse.(Int, split(l, ',')) for l in ylines])')
    sim = Dict{Tuple{String, Int}, NamedTuple}()   # (stat, trait) -> vectors over seeds
    for r in _ppc_csv("r_sim_summary.csv")
        key = (String(r[2]), parse(Int, r[3]))
        v = get!(sim, key, (m = Float64[], s = Float64[], p = Float64[]))
        push!(v.m, parse(Float64, r[4])); push!(v.s, parse(Float64, r[5]))
        push!(v.p, parse(Float64, r[6]))
    end
    obs = Dict((String(r[1]), parse(Int, r[2])) => parse(Float64, r[3]) for r in _ppc_csv("r_observed.csv"))
    fitR = Dict(String(r[1]) => parse(Float64, r[2]) for r in _ppc_csv("r_fit.csv"))
    return Y, sim, obs, fitR
end

# Julia side: per (stat, trait), vectors over seeds of sim_mean, sim_sd and p_value.
function _ppc_julia(fit, Y; offset = 1000)
    out = Dict{Tuple{String, Int}, NamedTuple}()
    observed = Dict{Tuple{String, Int}, Float64}()
    for s in _PPC_SEEDS
        pc = GLLVModels.predictive_check(fit, Y; nsim = _PPC_NSIM,
                                         rng = MersenneTwister(offset + s), stats = _PPC_STATS)
        for i in eachindex(pc.stat)
            key = (pc.stat[i], pc.trait[i])
            v = get!(out, key, (m = Float64[], s = Float64[], p = Float64[]))
            push!(v.m, pc.sim_mean[i]); push!(v.s, pc.sim_sd[i]); push!(v.p, pc.p_value[i])
            observed[key] = pc.observed[i]
        end
    end
    return out, observed
end

# The rule. Returns the list of failed (check, stat, trait) entries.
function _ppc_rule(jl, r; loc = 0.15, spr = 0.10, pv = 0.15)
    bad = Tuple{String, String, Int}[]
    worst = (loc = 0.0, spr = 0.0, pv = 0.0)
    for key in sort(collect(keys(r)))
        J, R = jl[key], r[key]
        sdbar = (mean(J.s) + mean(R.s)) / 2
        dloc = abs(mean(J.m) - mean(R.m)) / sdbar
        dspr = abs(mean(J.s) / mean(R.s) - 1)
        dpv = abs(mean(J.p) - mean(R.p))
        worst = (loc = max(worst.loc, dloc), spr = max(worst.spr, dspr), pv = max(worst.pv, dpv))
        dloc > loc && push!(bad, ("location", key...))
        dspr > spr && push!(bad, ("spread", key...))
        dpv > pv && push!(bad, ("pvalue", key...))
    end
    return bad, worst
end

# Same fit with beta and Lambda replaced: a deliberately wrong simulator.
# Positional constructor: a new field in PoissonFit gives a loud MethodError here;
# add the field to this call.
_ppc_with(fit; beta = fit.β, lambda = fit.Λ) =
    GLLVModels.PoissonFit(beta, lambda, fit.link, fit.loglik, fit.converged, fit.iterations,
                          fit.alpha_lv, fit.theta_packed, fit.hessian, fit.integration,
                          fit.offset, fit.weights, fit.optimizer_info)

@testset "ext_predictive_check: distribution-level parity with gllvmTMB simulate()" begin
    Y, sim, obs, fitR = _ppc_load()
    @test size(Y) == (4, 80)
    @test length(sim) == 12 && all(length(v.m) == 10 for v in values(sim))
    fit = fit_poisson_gllvm(Y; K = 1)
    @test fit.converged

    @testset "fit entering the simulator matches R" begin
        LLt = vec(sum(abs2, fit.Λ; dims = 2))
        for t in 1:4
            @test abs(fit.β[t] - fitR["beta$t"]) < 1e-4
            @test abs(LLt[t] - fitR["LLt$(t)$(t)"]) < 1e-4
        end
    end

    jl, observed = _ppc_julia(fit, Y)

    @testset "observed statistics equal R's" begin
        for key in keys(obs)
            @test observed[key] ≈ obs[key] atol = 1e-6
        end
    end

    @testset "rule passes for the real simulator" begin
        bad, worst = _ppc_rule(jl, sim)
        @info "predictive_check parity: worst location $(round(worst.loc, digits = 3)) (limit 0.15), " *
              "spread $(round(worst.spr, digits = 3)) (0.10), p-value $(round(worst.pv, digits = 3)) (0.15)"
        @test isempty(bad)
    end

    # Checks on the rule, not on the package: the rule has to reject simulators that
    # are wrong. Intercepts 5% of a log unit too high (about 0.45 SD on the mean of
    # trait 1), and loadings 30% too large (spread of the unit-level statistics).
    @testset "rule rejects a wrong simulator" begin
        for (label, wrong) in (("intercept shift", _ppc_with(fit; beta = fit.β .+ 0.05)),
                               ("loadings x1.3", _ppc_with(fit; lambda = 1.3 .* fit.Λ)))
            jlw, _ = _ppc_julia(wrong, Y)
            bad, _ = _ppc_rule(jlw, sim)
            @test !isempty(bad)
            @info "wrong simulator ($label): $(length(bad)) of 36 checks rejected"
        end
        # Control: a shift of 0.002 (about 0.2% of the mean) is below the resolution.
        jlc, _ = _ppc_julia(_ppc_with(fit; beta = fit.β .+ 0.002), Y)
        badc, _ = _ppc_rule(jlc, sim)
        @test isempty(badc)
    end
end
