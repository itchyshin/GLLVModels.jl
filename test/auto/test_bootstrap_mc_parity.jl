using GLLVModels, Test, Statistics, Distributions, DelimitedFiles, Logging

# Bootstrap Monte Carlo parity with R (refs #1649; scorecard rows ext_bootstrap_Sigma and ext_confint_bootstrap).
#
# The random streams of R and Julia differ, so a bootstrap interval cannot be compared number by number.
# What can be compared is the DISTRIBUTION of the bootstrap output over seeds.
#
# THE RULE
#   1. Same fit on both sides (point estimates agree at the usual 1e-4 comparator) and no failed replicate.
#   2. Both sides run S seeds with the same number of replicates B and the same percentile definition
#      (type 7). Under parity the per-seed statistics (lower bound, upper bound, bootstrap standard
#      deviation, bootstrap mean) are then draws from ONE distribution in both languages, finite-B bias
#      included, so their seed-averages may differ only by Monte Carlo error.
#   3. For every quantity q: z_q = (mean_J - mean_R) / sqrt(s_J^2 / S_J + s_R^2 / S_R), with s the standard
#      deviation ACROSS SEEDS. |z_q| must be at most the two-sided Student-t critical value (Welch degrees of
#      freedom) with a Sidak correction over all m quantities of the family, at false-alarm rate alpha = 0.01
#      per family. The band therefore scales with the observed across-seed spread; the hand-chosen inputs
#      are alpha and the three resolutions below (provisional; to be approved, see #1649).
#   4. A pass must also be informative. The band, critical value times the standard error of the
#      difference, must be narrower than a declared resolution, in units of the bootstrap standard
#      deviation of the entry: 0.15 for the interval ends, 0.05 for the bootstrap standard deviation and
#      mean. A noisier run fails as "cannot tell", it does not pass.
#   5. Sanity checks on the rule itself (they transform the Julia draws, they do not exercise package code):
#      90% in place of 95% ends, draws spread out by 10%, and ends and means shifted by twice the
#      resolution must all be rejected. Mutations of the package code (the bootstrap simulator) were run
#      outside CI when this test was written and were rejected.
#
# FALSE ALARMS. The file evaluates two families (Sigma: m = 60 quantities; fixed effects: m = 10), each at
# alpha = 0.01, so one evaluation fails by chance with probability up to about 0.02 (the resolution checks
# also depend on the draws). The result is deterministic for a fixed Julia version and fitter (fixed seeds),
# but a new Julia release (CI runs '1.10' and '1'), a change to the random stream, to the refit path or to the
# optimizer redraws all the draws, and each such change is a fresh draw of that roughly 2% chance.
# ON FAILURE: rerun with more Julia seeds (for example _BMC_SEEDS = 1:90, _BMC_FIXED_SEEDS = 1:60) before
# calling it a regression. A real regression stays rejected as the seeds grow; a chance failure does not.
#
# R side: test/fixtures/bootstrap_mc_parity (gllvmTMB 0.8.0, 150 seeds x 999 replicates; see its README and
# PROVENANCE.md). R has no fixed-effect bootstrap (confint(method = "bootstrap") returns the Wald interval
# there), so the fixed-effect bootstrap has no R twin. It is tested against the Wald interval instead: for
# trait intercepts of a Gaussian fit the estimator is the sample mean, so the bootstrap draws are normal
# around the estimate with the Wald standard error, and the percentile ends must sit where the type-7 2.5%
# and 97.5% percentiles of 999 normal draws sit on average: 1.951 SE from the estimate, not 1.960. Comparing
# with 1.960 raises the false-alarm rate of this family, and raises it further as the seeds grow.
# What this shows is agreement within about 0.1 Wald SE (the band).
#
# Not covered: fits with a unique variance (has_diag = true), other tiers, R / communality / ICC, families
# other than Gaussian. Cost: about 30,000 Gaussian refits plus 20 x 999 for the fixed effects; about 50 to
# 100 s on one thread.

const _BMC_FIX = normpath(joinpath(@__DIR__, "..", "fixtures", "bootstrap_mc_parity"))
const _BMC_ALPHA = 0.01            # false-alarm rate per family (two families in this file)
const _BMC_B = 999                 # replicates per seed; must equal the B behind r_per_seed.csv
const _BMC_SEEDS = 1:30            # Julia seeds for bootstrap_Sigma_r
const _BMC_FIXED_SEEDS = 1:20      # Julia seeds for the fixed-effect bootstrap
const _BMC_RES_END = 0.15          # declared resolution, interval ends (bootstrap-SD units)
const _BMC_RES_MOMENT = 0.05       # declared resolution, bootstrap SD and mean (bootstrap-SD units)
const _BMC_END_FIXED = 1.951        # expected distance, in SE, of the type-7 95% percentile ends of _BMC_B normal draws
const _BMC_RES_FIXED = 0.10        # declared resolution, fixed-effect interval ends (bootstrap-SD units)

_bmc_quiet(f) = with_logger(f, NullLogger())
_bmc_tcrit(df, m) = quantile(TDist(df), 1 - (1 - (1 - _BMC_ALPHA)^(1 / m)) / 2)

# Welch comparison of per-seed statistics: rows are seeds, columns are quantities.
function _bmc_welch(A::AbstractMatrix, Bm::AbstractMatrix)
    va = vec(var(A; dims = 1)) ./ size(A, 1)
    vb = vec(var(Bm; dims = 1)) ./ size(Bm, 1)
    se = sqrt.(va .+ vb)
    z = (vec(mean(Bm; dims = 1)) .- vec(mean(A; dims = 1))) ./ se
    df = (va .+ vb) .^ 2 ./ (va .^ 2 ./ (size(A, 1) - 1) .+ vb .^ 2 ./ (size(Bm, 1) - 1))
    return (z = z, se = se, tcrit = _bmc_tcrit.(df, length(z)))
end

# Per-seed statistics of a seeds x replicates x entries array of draws: [lower | upper | sd | mean].
# `spread` and `shift` (a vector over entries) build deliberately wrong outputs for the sanity checks.
function _bmc_stats(draws::Array{Float64, 3}; conf = 0.95, spread = 1.0, shift = zeros(size(draws, 3)))
    S, _, E = size(draws)
    out = zeros(S, 4E)
    for s in 1:S, e in 1:E
        v = draws[s, :, e]
        v = mean(v) .+ spread .* (v .- mean(v)) .+ shift[e]
        out[s, e] = quantile(v, (1 - conf) / 2)
        out[s, E + e] = quantile(v, 1 - (1 - conf) / 2)
        out[s, 2E + e] = std(v)
        out[s, 3E + e] = mean(v)
    end
    return out
end

@testset "bootstrap Monte Carlo parity with R (refs #1649)" begin
    Yraw, _ = readdlm(joinpath(_BMC_FIX, "gauss_y.csv"), ','; header = true)
    Y = permutedims(Float64.(Yraw))                          # traits x units
    p = size(Y, 1)
    fit = _bmc_quiet(() -> fit_gllvm(Y; family = Normal(), K = 1))
    ut = [(i, j) for j in 1:p for i in 1:j]                   # column-major upper triangle, as in the fixture
    E = length(ut)

    Rraw, Rhdr = readdlm(joinpath(_BMC_FIX, "r_per_seed.csv"), ','; header = true)
    Rstats = Float64.(Rraw[:, 2:end])                         # seeds x [lo | hi | sd | mean]
    @test vec(Rhdr)[2:end] == [string(k, "_S", i, "_", j) for k in ("lo", "hi", "sd", "mean") for (i, j) in ut]
    Rpe = vec(Float64.(readdlm(joinpath(_BMC_FIX, "r_point_est.csv"), ','; header = true)[1]))
    sd_boot = vec(mean(Rstats[:, (2E + 1):(3E)]; dims = 1))   # bootstrap SD of each entry (R side)
    unit = repeat(sd_boot, 4)

    @testset "bootstrap_Sigma_r against gllvmTMB bootstrap_Sigma" begin
        S = length(_BMC_SEEDS)
        draws = zeros(S, _BMC_B, E)
        lower = zeros(S, E); upper = zeros(S, E)
        n_failed = 0
        pe = Float64[]
        for (k, s) in enumerate(_BMC_SEEDS)
            b = _bmc_quiet(() -> bootstrap_Sigma_r(fit; y = Y, n_boot = _BMC_B, level = :B, what = :Sigma, seed = s,
                                                  progress = false, keep_draws = true))
            n_failed += b.n_failed
            k == 1 && (pe = [b.point_est.Sigma_B[i, j] for (i, j) in ut])
            for r in 1:_BMC_B, (e, (i, j)) in enumerate(ut)
                draws[k, r, e] = b.draws[r].Sigma_B[i, j]
            end
            lower[k, :] = [b.ci_lower.Sigma_B[i, j] for (i, j) in ut]
            upper[k, :] = [b.ci_upper.Sigma_B[i, j] for (i, j) in ut]
        end

        # 1. same fit, nothing lost
        @test all(abs.(pe .- Rpe) .<= 1e-6 .+ 1e-4 .* max.(abs.(pe), abs.(Rpe)))
        @test n_failed == 0
        @test all(isfinite, draws)

        # 2. the statistics tested are the function's own bounds
        J = _bmc_stats(draws)
        @test J[:, 1:E] ≈ lower rtol = 1e-12
        @test J[:, (E + 1):(2E)] ≈ upper rtol = 1e-12

        # 3. Julia and R seed-averages differ by Monte Carlo error only
        w = _bmc_welch(Rstats, J)
        @test all(abs.(w.z) .<= w.tcrit)

        # 4. and that statement is informative
        band = w.tcrit .* w.se ./ unit
        @test maximum(band[1:(2E)]) <= _BMC_RES_END
        @test maximum(band[(2E + 1):(4E)]) <= _BMC_RES_MOMENT

        # 5. sanity checks on the rule: wrong Julia outputs are rejected on every quantity they change
        w90 = _bmc_welch(Rstats, _bmc_stats(draws; conf = 0.90))
        @test all(abs.(w90.z[1:(2E)]) .> w90.tcrit[1:(2E)])
        wsp = _bmc_welch(Rstats, _bmc_stats(draws; spread = 1 + 2 * _BMC_RES_MOMENT))
        @test all(abs.(wsp.z[(2E + 1):(3E)]) .> wsp.tcrit[(2E + 1):(3E)])
        wsh = _bmc_welch(Rstats, _bmc_stats(draws; shift = 2 * _BMC_RES_END .* sd_boot))
        sh = vcat(1:(2E), (3E + 1):(4E))
        @test all(abs.(wsh.z[sh]) .> wsh.tcrit[sh])

        @info "bootstrap_Sigma_r vs R" max_abs_z = maximum(abs.(w.z)) tcrit = minimum(w.tcrit) band_ends = maximum(band[1:(2E)]) band_moments = maximum(band[(2E + 1):(4E)])
    end

    @testset "comparison point: expected percentile ends of _BMC_B normal draws" begin
        # E[Z_(k)] of _BMC_B standard normal draws, by integrating over the order statistic's Beta law
        E_order(k) = sum(quantile(Normal(), u) * pdf(Beta(k, _BMC_B - k + 1), u) for u in 5e-6:1e-5:1) * 1e-5
        h = (_BMC_B - 1) * 0.025 + 1                         # type-7 position
        k = floor(Int, h)
        @test -((k + 1 - h) * E_order(k) + (h - k) * E_order(k + 1)) ≈ _BMC_END_FIXED atol = 1e-3
    end

    @testset "fixed-effect bootstrap against the Wald centre and standard error" begin
        wald = _bmc_quiet(() -> confint(fit; y = Y))
        @test wald.term[1:p] == [string("beta[", j, "]") for j in 1:p]   # the trait intercepts
        centre = (wald.lower[1:p] .+ wald.upper[1:p]) ./ 2
        se_wald = (wald.upper[1:p] .- wald.lower[1:p]) ./ (2 * quantile(Normal(), 0.975))
        S = length(_BMC_FIXED_SEEDS)
        ends = zeros(S, 2p)
        for (k, s) in enumerate(_BMC_FIXED_SEEDS)
            r = _bmc_quiet(() -> confint(fit; y = Y, method = :bootstrap, n_boot = _BMC_B, seed = s))
            @test r.method == :bootstrap
            @test r.n_converged == _BMC_B
            @test r.term[1:p] == wald.term[1:p]
            ends[k, :] = vcat(r.lower[1:p], r.upper[1:p])
        end
        m = vec(mean(ends; dims = 1))
        se = vec(std(ends; dims = 1)) ./ sqrt(S)
        tcrit = _bmc_tcrit(S - 1, 2p)
        target = vcat(centre .- _BMC_END_FIXED .* se_wald, centre .+ _BMC_END_FIXED .* se_wald)
        @test all(abs.(m .- target) .<= tcrit .* se)
        @test maximum(tcrit .* se ./ vcat(se_wald, se_wald)) <= _BMC_RES_FIXED
        # sanity check on the rule: the 90% Wald ends are rejected
        z95 = quantile(Normal(), 0.95)
        @test all(abs.(m .- vcat(centre .- z95 .* se_wald, centre .+ z95 .* se_wald)) .> tcrit .* se)
        @info "fixed-effect bootstrap vs Wald" max_abs_z = maximum(abs.(m .- target) ./ se) tcrit = tcrit band = maximum(tcrit .* se ./ vcat(se_wald, se_wald))
    end
end
