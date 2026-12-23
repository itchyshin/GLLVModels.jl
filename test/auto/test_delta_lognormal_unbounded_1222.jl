using Test, GLLVModels, LinearAlgebra, Random, StableRNGs

# refs #1243, #1319. The delta-lognormal likelihood has no finite maximum when a species with
# its own sdlog has positive values that are all equal (one positive value counts): its sdlog
# goes to 0 and the log-likelihood rises without limit. The search then stops at an arbitrary
# point and could report `converged = true`. Such a fit now comes back with the same numbers,
# `converged = false` and one warning that names the species. The maths is in
# docs/dev-log/decisions/2026-12-22-delta-lognormal-unbounded-likelihood.md.
# Simulated tables use StableRNGs, so they are the same on every Julia version.

@testset "DeltaLogNormal: species with equal positive values are found (#1243)" begin
    eqsp = GLLVModels._dln_equal_positive_species
    Y = [0.0 2.0 0.0 2.0 2.0;       # three equal positive values
         1.5 0.0 0.0 0.0 0.0;       # one positive value
         0.0 0.0 0.0 0.0 0.0;       # none: neither listed nor counted
         1.0 2.0 3.0 0.0 0.5]       # unequal
    sp, np, cv, nvar = eqsp(Y, nothing)
    @test sp == [1, 2] && np == [3, 1] && cv == [log(2.0), log(1.5)] && nvar == 1
    # The offset is removed first: equal values with unequal offsets are not equal ...
    O = zeros(4, 5); O[1, 4] = 0.25
    sp, np, cv, nvar = eqsp(Y, O)
    @test sp == [2] && np == [1] && nvar == 2
    # ... and unequal values are equal when the offset explains their differences.
    O = zeros(4, 5); O[4, :] = [log(1.0), log(2.0), log(3.0), 0.0, log(0.5)]
    sp, np, cv, nvar = eqsp(Y, O)
    @test sp == [1, 2, 4] && np == [3, 1, 4] && cv[3] == 0.0 && nvar == 0
    @test eqsp([0 3 3; 1 2 0], nothing)[1] == [1]        # an integer table
    @test eqsp(zeros(2, 3), nothing) == (Int[], Int[], Float64[], 0)
    # Values one part in 1e12 apart are not equal. Such data have a finite maximum (the sdlog
    # is the small spread) and must not be reported.
    @test eqsp([2.0 2.0 * (1 + 1e-12) 0.0], nothing) == (Int[], Int[], Float64[], 1)
    # Equal up to rounding is equal: one rate times unequal effort, with the log effort as the
    # offset, gives `log y - offset` that differs in the last digit. A rate that is one part in
    # 1e12 larger at one site is still a difference.
    e = [1.0 2.0 3.0 5.0 10.0]; ue = log.(0.3 .* e) .- log.(e)
    @test 0 < maximum(ue) - minimum(ue) < 1e-15
    @test eqsp(0.3 .* e, log.(e)) == ([1], [5], [ue[1]], 0)
    @test eqsp(0.3 .* e .* [1 1 1 1 1 + 1e-12], log.(e)) == (Int[], Int[], Float64[], 1)
    # The warning names at most ten species and counts the rest.
    Ym = zeros(12, 3)
    for t in 1:12
        Ym[t, 1 + t % 3] = t
    end
    w12 = Regex("brackets\\): " * join(("$t \\(1\\)" for t in 1:10), ", ") * " and 2 more\\. ")
    @test (@test_logs (:warn, w12) GLLVModels._dln_unbounded(Ym, nothing, :separate, :species,
                                                            θ -> 0.0, zeros(1), 0))
end

@testset "DeltaLogNormal: the paths along which the log-likelihood has no limit (#1243)" begin
    rng = StableRNG(11)
    p, n, K = 4, 30, 2
    Y = [rand(rng) < 0.6 ? exp(randn(rng)) : 0.0 for t in 1:p, i in 1:n]
    for i in 1:n
        Y[2, i] > 0 && (Y[2, i] = 3.0)                   # species 2: equal positive values
    end
    n2 = count(>(0), view(Y, 2, :))
    @test n2 >= 5
    βz = randn(rng, p); βc = randn(rng, p); Λ = randn(rng, p, K); σ = 0.5 .+ rand(rng, p)   # any point
    ll(βc, Λ, σ) = delta_lognormal_marginal_loglik_laplace(Y, Λ, βz, βc, σ)
    # :separate. Multiplying `βc[2] - log 3`, row 2 of Λ and σ[2] by α changes the value by
    # exactly -n2 log α, from any point. So no point is stationary.
    for α in (0.5, 0.1, 1e-3)
        βa = copy(βc); βa[2] = log(3.0) + α * (βc[2] - log(3.0))
        Λa = copy(Λ); Λa[2, :] .*= α
        σa = copy(σ); σa[2] *= α
        @test ll(βa, Λa, σa) - ll(βc, Λ, σ) ≈ -n2 * log(α) rtol = 1e-8
    end
    # :shared. With the predictor of species 2 at log 3 and its loadings at 0 the value gains
    # n2 for each e-fold of 1/σ[2] as well.
    βs = copy(βc); βs[2] = log(3.0)
    Λs = copy(Λ); Λs[2, :] .= 0.0
    lls(s2) = (σs = copy(σ); σs[2] = s2;
               delta_lognormal_marginal_loglik_laplace(Y, Λs, βs, βs, σs; Λz = Λs))
    @test lls(1e-5) - lls(1e-3) ≈ n2 * log(100) rtol = 1e-8
    # Two species that are both positive at one site only, K = 1: one unit per e-fold of
    # 1/sdlog, whatever the values. The fitter does not test this condition (it holds for
    # most sparse tables); the test records that the defect is wider than what is reported.
    Y2 = zeros(2, 6); Y2[1, 1:3] = [1.2, 0.7, 2.0]; Y2[2, 3:6] = [0.4, 1.1, 3.0, 0.9]
    u = log.([Y2[1, 3], Y2[2, 3]])                       # the joint site is site 3
    Λ2 = reshape([2.0, 1.0], 2, 1)                       # orthogonal to a = (1, -2); a'u = a'β
    g(e) = delta_lognormal_marginal_loglik_laplace(Y2, Λ2, zeros(2), u, fill(e, 2))
    @test g(1e-4) - g(1e-3) ≈ log(10) atol = 1e-4
    @test g(1e-6) - g(1e-5) ≈ log(10) atol = 1e-4
end

@testset "DeltaLogNormal :shared: a local maximum beside the rising path is left alone (#1243)" begin
    # One species, 80 sites, 5 positive values, all exp(3), K = 0. The log-likelihood is
    #   5 log π(b) + 75 log(1 - π(b)) - 5 log σ - 5 (3 - b)^2 / (2 σ^2) + constants.
    # It has no upper limit (b -> 3 and σ -> 0), and it also has a proper local maximum, where
    # σ = 3 - b and 80 π(b) = 5 (1 + 1 / (3 - b)): b = -2.53, σ = 5.53.
    n, npos = 80, 5
    Y = zeros(1, n); Y[1, 1:npos] .= exp(3.0)
    c = log(Y[1, 1])                                     # 3 up to rounding; the value the model sees
    negll = θ -> -delta_lognormal_marginal_loglik_laplace(Y, zeros(1, 0), θ[1:1], θ[1:1],
                                                          exp.(θ[2:2]); Λz = zeros(1, 0))
    h(b) = n / (1 + exp(-b)) - npos * (1 + 1 / (c - b))
    lo, hi = -6.0, 0.0
    for _ in 1:80
        mid = (lo + hi) / 2
        h(mid) < 0 ? (lo = mid) : (hi = mid)
    end
    b = (lo + hi) / 2
    @test b ≈ -2.53 atol = 0.01
    @test c - b ≈ 5.53 atol = 0.01
    θmax = [b, log(c - b)]
    for e in ([1.0, 0.0], [0.0, 1.0])
        @test abs(negll(θmax .+ 1e-5 .* e) - negll(θmax .- 1e-5 .* e)) / 2e-5 < 1e-6    # stationary
        @test negll(θmax .+ 0.05 .* e) > negll(θmax) && negll(θmax .- 0.05 .* e) > negll(θmax)
    end
    θrise = [c - 1e-4, log(1e-4)]                        # on the rising path
    # The path does pass the local maximum, but only at an sdlog below 5e-18: at σ = 1e-4 it
    # is still 150 units below, at σ = 1e-20 it is above.
    @test negll(θrise) > negll(θmax) + 150
    @test negll([c, log(1e-20)]) < negll(θmax)
    slope = GLLVModels._dln_path_slope
    @test abs(slope(negll, θmax, 1, 0, [1], [c], 1)) < 1e-4
    @test slope(negll, θrise, 1, 0, [1], [c], 1) ≈ npos rtol = 1e-2
    unbounded = GLLVModels._dln_unbounded
    quiet = Base.CoreLogging.Warn
    # At the local maximum nothing is reported.
    @test !(@test_logs min_level = quiet unbounded(Y, nothing, :shared, :species, negll, θmax, 0))
    # On the rising path the fit is reported, for one sdlog per species and for one common sdlog.
    w = r"no finite maximum.*: 1 \(5\)\. "
    @test (@test_logs (:warn, w) unbounded(Y, nothing, :shared, :species, negll, θrise, 0))
    @test (@test_logs (:warn, w) unbounded(Y, nothing, :shared, :shared, negll, θrise, 0))
    # The cut is at half of the number of positive values. In this example the slope along
    # the path depends on b only: npos - (npos - n π(b)) (b - c). It falls from npos at the
    # occurrence logit to 0 at the local maximum. A point where it is 0.3 npos is left alone
    # and a point where it is 0.7 npos is reported, for both dispersion modes.
    spath(b) = npos - (npos - n / (1 + exp(-b))) * (b - c)
    function b_with_slope(target)
        lo, hi = log(npos / (n - npos)), θmax[1]
        for _ in 1:80
            mid = (lo + hi) / 2
            spath(mid) > target ? (lo = mid) : (hi = mid)
        end
        (lo + hi) / 2
    end
    for (frac, reported) in ((0.3, false), (0.7, true)), dg in (:species, :shared)
        θ = [b_with_slope(frac * npos), 0.0]
        @test slope(negll, θ, 1, 0, [1], [c], 1) ≈ frac * npos atol = 1e-3
        if reported
            @test (@test_logs (:warn, w) unbounded(Y, nothing, :shared, dg, negll, θ, 0))
        else
            @test !(@test_logs min_level = quiet unbounded(Y, nothing, :shared, dg, negll, θ, 0))
        end
    end
    # Two such species, one on its rising path and one at its local maximum (K = 0, so the
    # objective is a sum over species): the fit is reported and only the rising one is named.
    Y2 = zeros(2, n); Y2[1, 1:20] .= 1.5; Y2[2, 1:npos] .= exp(3.0); c1 = log(1.5)
    nll2 = θ -> (sd = length(θ) == 3 ? exp(θ[3]) : exp.(θ[3:4]);
                 -delta_lognormal_marginal_loglik_laplace(Y2, zeros(2, 0), θ[1:2], θ[1:2], sd; Λz = zeros(2, 0)))
    @test (@test_logs (:warn, r"no finite maximum.*: 1 \(20\)\. ") unbounded(
        Y2, nothing, :shared, :species, nll2, [c1 - 1e-4, θmax[1], log(1e-4), θmax[2]], 0))
    # One common sdlog: every species moves along the path. Species 2 is 5 sdlogs from its
    # common value here, so the slope would be negative if that species were left behind.
    @test (@test_logs (:warn, r"no finite maximum.*: 1 \(20\), 2 \(5\)\. ") unbounded(
        Y2, nothing, :shared, :shared, nll2, [c1 - 1e-3, c - 1e-2, log(2e-3)], 0))
    # If the objective cannot be evaluated beside the estimate (it then returns 1e12) the
    # slope cannot be read, and nothing is reported here.
    bad = θ -> 1e12
    @test isnan(slope(bad, θrise, 1, 0, [1], [c], 1))
    @test !(@test_logs min_level = quiet unbounded(Y, nothing, :shared, :species, bad, θrise, 0))
    @test !(@test_logs min_level = quiet unbounded(Y, nothing, :shared, :shared, bad, θrise, 0))
    # At the end of the number range the slope cannot be read: a step of 0.001 in the logarithm
    # does not change an sdlog of 2e-323, so the two objective values are equal. Only a search
    # that kept rising gets that far (one simulated fit did, and came back as converged with a
    # log-likelihood of 9838.8), so it is reported.
    θedge = [c, -743.0]
    @test exp(θedge[2] + 1e-3) == exp(θedge[2] - 1e-3)
    @test negll(θedge) < negll(θmax) - 3000
    @test slope(negll, θedge, 1, 0, [1], [c], 1) == Inf
    @test (@test_logs (:warn, w) unbounded(Y, nothing, :shared, :species, negll, θedge, 0))
    @test (@test_logs (:warn, w) unbounded(Y, nothing, :shared, :shared, negll, θedge, 0))
    # Above that end the slope is read as before.
    @test slope(negll, [c, log(1e-150)], 1, 0, [1], [c], 1) ≈ npos rtol = 1e-2
    # :separate has no stationary point on such data, so any point is reported.
    @test (@test_logs (:warn, w) unbounded(Y, nothing, :separate, :species, negll, [-2.7, 1.0, 0.5], 0))
    # A species with unequal positive values: nothing to report, under either predictor.
    Yv = copy(Y); Yv[1, 1] = exp(2.0)
    for pred in (:separate, :shared), θ in (θrise, θedge)
        @test !(@test_logs min_level = quiet unbounded(Yv, nothing, pred, :species, negll, θ, 0))
    end
end

@testset "DeltaLogNormal :shared: the path slope with several species and a latent variable (#1243)" begin
    # Three species, all with equal positive values, K = 1. θ is laid out as in the fitter: the
    # three intercepts, the loadings column, then the log sdlog (one, or one per species).
    Y = zeros(3, 40); Y[1, 1:10] .= 2.0; Y[2, 5:30] .= 0.3; Y[3, 38] = 7.0
    cv = log.([2.0, 0.3, 7.0]); npos = [10, 26, 1]
    β = [0.5, -1.2, 1.0]; λ = [0.4, -0.3, 0.2]; h = 1e-3
    slope = GLLVModels._dln_path_slope
    ll(b, l, sd) = delta_lognormal_marginal_loglik_laplace(Y, reshape(l, 3, 1), b, b, sd;
                                                           Λz = reshape(l, 3, 1))
    # One common sdlog: all species move together. The helper's slope is the difference
    # quotient of the log-likelihood along the path built by hand.
    s = 0.05
    negll1 = θ -> -ll(θ[1:3], θ[4:6], exp(θ[7]))
    byhand1(τ) = (a = exp(τ); -ll(cv .+ a .* (β .- cv), a .* λ, a * s))
    @test slope(negll1, vcat(β, λ, log(s)), 3, 1, [1, 2, 3], cv, 0) ≈
          (byhand1(h) - byhand1(-h)) / (2h) rtol = 1e-6
    # On the path itself (intercepts at the common values, loadings 0) only the sdlog moves,
    # and the slope is the number of positive cells.
    @test slope(negll1, vcat(cv, zeros(3), log(1e-3)), 3, 1, [1, 2, 3], cv, 0) ≈ sum(npos) rtol = 1e-6
    # One sdlog per species: only species 2 moves, with its own sdlog.
    sv = [0.7, 0.05, 1.1]
    negll3 = θ -> -ll(θ[1:3], θ[4:6], exp.(θ[7:9]))
    function byhand3(τ)
        a = exp(τ); b = copy(β); l = copy(λ); sd = copy(sv)
        b[2] = cv[2] + a * (β[2] - cv[2]); l[2] *= a; sd[2] *= a
        -ll(b, l, sd)
    end
    @test slope(negll3, vcat(β, λ, log.(sv)), 3, 1, [2], cv[2:2], 2) ≈
          (byhand3(h) - byhand3(-h)) / (2h) rtol = 1e-6
    b2 = copy(β); b2[2] = cv[2]; l2 = copy(λ); l2[2] = 0.0
    @test slope(negll3, vcat(b2, l2, log.([0.7, 1e-3, 1.1])), 3, 1, [2], cv[2:2], 2) ≈ npos[2] rtol = 1e-6
end

@testset "DeltaLogNormal: a fit on data with no finite maximum is not reported converged (#1243)" begin
    function sim(seed, p, n, K, pocc)
        rng = StableRNG(seed)
        L = 0.6 .* randn(rng, p, K); b = randn(rng, p); s = 0.3 .+ rand(rng, p); Z = randn(rng, K, n)
        [rand(rng) < pocc ? exp(b[t] + dot(L[t, :], Z[:, i]) + s[t] * randn(rng)) : 0.0
         for t in 1:p, i in 1:n]
    end
    quiet = Base.CoreLogging.Warn
    named(s) = Regex("no finite maximum.*: " * s * "\\. ")
    unbounded(logs) = any(l -> occursin("no finite maximum", string(l.message)), logs)
    Y0 = sim(3, 4, 60, 1, 0.7)

    # Ordinary data: no warning and converged, for both predictors and both dispersion modes.
    for pred in (:separate, :shared), dg in (:species, :shared)
        f = @test_logs min_level = quiet fit_delta_lognormal_gllvm(Y0; K = 1, predictor = pred, disp_group = dg)
        @test f.converged
    end

    # One positive value in species 2, one sdlog per species.
    Y1 = copy(Y0); Y1[2, :] .= 0.0; Y1[2, 7] = 2.5
    f = @test_logs (:warn, named("2 \\(1\\)")) match_mode = :any fit_delta_lognormal_gllvm(Y1; K = 1)
    @test !f.converged
    @test all(isfinite, f.βz) && all(isfinite, f.βc) && all(isfinite, f.Λc) && all(isfinite, f.σ)
    # The numbers are those of the search: `loglik` is the objective at the returned estimates.
    @test delta_lognormal_marginal_loglik_laplace(Y1, f.Λc, f.βz, f.βc, f.σ) ≈ f.loglik atol = 1e-8
    # The same data with one common sdlog have a finite maximum there: left alone.
    f = @test_logs min_level = quiet fit_delta_lognormal_gllvm(Y1; K = 1, disp_group = :shared)
    @test f.converged

    # Equal positive values in species 3, with and without latent variables.
    Y2 = copy(Y0)
    for i in axes(Y2, 2)
        Y2[3, i] > 0 && (Y2[3, i] = 1.7)
    end
    n3 = count(>(0), view(Y2, 3, :))
    for K in (0, 1)
        f = @test_logs (:warn, named("3 \\($n3\\)")) match_mode = :any fit_delta_lognormal_gllvm(Y2; K = K)
        @test !f.converged
    end
    # Both defects at once: both species are named.
    Y3 = copy(Y2); Y3[2, :] .= Y1[2, :]
    f = @test_logs (:warn, named("2 \\(1\\), 3 \\($n3\\)")) match_mode = :any fit_delta_lognormal_gllvm(Y3; K = 1)
    @test !f.converged

    # One common sdlog: reported when every species with positive values has them equal.
    Y4 = zeros(3, 40); Y4[1, 1:10] .= 2.0; Y4[2, 5:30] .= 0.3; Y4[3, 38] = 7.0
    f = @test_logs (:warn, r"no finite maximum.*one common sdlog.*: 1 \(10\), 2 \(26\), 3 \(1\)\. ") match_mode = :any fit_delta_lognormal_gllvm(
        Y4; K = 1, disp_group = :shared)
    @test !f.converged

    # Offset. Equality is judged on log y - offset: species 3 of Y2 is no longer equal-valued
    # when its offsets differ, and a species with unequal values is when the offset explains
    # them (one rate of 0.3 at efforts 1, 3 and 5; `log y - offset` differs in the last digit).
    O = zeros(4, 60); O[3, :] .= 0.3 .* randn(StableRNG(5), 60)
    logs, f = Test.collect_test_logs(min_level = quiet) do
        fit_delta_lognormal_gllvm(Y2; K = 1, offset = O)
    end
    @test !unbounded(logs)
    Y5 = copy(Y0); O5 = zeros(4, 60); k = 0
    for i in axes(Y5, 2)
        Y5[3, i] > 0 || continue
        e = (1.0, 3.0, 5.0)[1 + (k += 1) % 3]; Y5[3, i] = 0.3 * e; O5[3, i] = log(e)
    end
    f = @test_logs (:warn, named("3 \\($n3\\)")) match_mode = :any fit_delta_lognormal_gllvm(Y5; K = 1, offset = O5)
    @test !f.converged
    # The values of Y differ here, so the warning says on which scale they are equal.
    @test_logs (:warn, r"all equal on the scale `log y - offset`") match_mode = :any fit_delta_lognormal_gllvm(Y5; K = 1, offset = O5)
    logs, f = Test.collect_test_logs(min_level = quiet) do
        fit_delta_lognormal_gllvm(Y5; K = 1)             # without the offset the values differ
    end
    @test !unbounded(logs)

    # The verdict of the search still counts: a search stopped after two iterations is not
    # converged, on ordinary data (nothing to report) and on such data (reported as well).
    for pred in (:separate, :shared)
        f = @test_logs min_level = quiet fit_delta_lognormal_gllvm(Y0; K = 1, predictor = pred, iterations = 2)
        @test !f.converged
    end
    f = @test_logs (:warn, named("2 \\(1\\)")) match_mode = :any fit_delta_lognormal_gllvm(Y1; K = 1, iterations = 2)
    @test !f.converged

    # `fit_gllvm` reaches the same fitter.
    f = @test_logs (:warn, named("2 \\(1\\)")) match_mode = :any fit_gllvm(Y1; family = DeltaLogNormal(), K = 1)
    @test !f.converged
end

@testset "DeltaLogNormal :shared: reported only when the search is still rising (#1243)" begin
    function sim(seed, p, n, K, pocc)
        rng = StableRNG(seed)
        L = 0.6 .* randn(rng, p, K); b = randn(rng, p); s = 0.3 .+ rand(rng, p); Z = randn(rng, K, n)
        [rand(rng) < pocc ? exp(b[t] + dot(L[t, :], Z[:, i]) + s[t] * randn(rng)) : 0.0
         for t in 1:p, i in 1:n]
    end
    quiet = Base.CoreLogging.Warn
    Y0 = sim(3, 4, 60, 1, 0.7)
    # Species 3 with every positive value at exp(its occurrence logit): the log values and the
    # occurrence logit agree, no local maximum exists, and the search runs along the path.
    Y6 = copy(Y0); n3 = count(>(0), view(Y6, 3, :)); c3 = exp(log(n3 / (60 - n3)))
    for i in axes(Y6, 2)
        Y6[3, i] > 0 && (Y6[3, i] = c3)
    end
    f = @test_logs (:warn, Regex("no finite maximum.*: 3 \\($n3\\)\\. ")) match_mode = :any fit_delta_lognormal_gllvm(
        Y6; K = 1, predictor = :shared)
    @test !f.converged
    @test f.σ[3] < 1e-3
    # The check reads the objective beside the estimate. The returned numbers must still be
    # those of the search: `loglik` is the objective at the returned estimates. (The
    # objective inside the fitter assigns to the same local names as the estimates, so a
    # check placed after they are unpacked returned an sdlog that was off by a factor
    # exp(-0.001), and this difference was 0.04.)
    @test delta_lognormal_marginal_loglik_laplace(Y6, f.Λc, f.βc, f.βc, f.σ; Λz = f.Λc) ≈ f.loglik atol = 1e-8
    # One positive value far from the occurrence logit of its species, no latent variable: the
    # search ends at the local maximum, where sdlog = log y - β and n π(β) = 1 + 1 / sdlog.
    # The supremum is infinite here too, but the returned point is a maximum, so the fit is
    # left alone.
    Y1 = copy(Y0); Y1[2, :] .= 0.0; Y1[2, 7] = 2.5
    f = @test_logs min_level = quiet fit_delta_lognormal_gllvm(Y1; K = 0, predictor = :shared)
    @test f.converged
    @test f.σ[2] > 1
    @test f.σ[2] ≈ log(2.5) - f.βc[2] rtol = 1e-4
    @test 60 / (1 + exp(-f.βc[2])) ≈ 1 + 1 / f.σ[2] rtol = 1e-3
    # With a latent variable the search may also end where that variable reproduces the one
    # value (a small sdlog, the log-likelihood flat in it). That is not the rising path, and
    # the fit is left alone as well.
    f = @test_logs min_level = quiet fit_delta_lognormal_gllvm(Y1; K = 1, predictor = :shared)
    @test f.converged
    # The check reads the search that is returned. For very small responses the fitter searches
    # twice (see its comment). Here the first search stops on the rising path and the second
    # one ends at the local maximum, so there is nothing to report.
    Y7 = zeros(1, 40); Y7[1, 1:29] .= 1e-8
    f = @test_logs min_level = quiet fit_delta_lognormal_gllvm(Y7; K = 1, predictor = :shared)
    @test f.converged
    @test f.σ[1] > 10
end

@testset "DeltaLogNormal bootstrap: one warning per call, with the number of draws kept (#1649)" begin
    quiet = Base.CoreLogging.Warn
    warnings(f) = (r = Test.collect_test_logs(f; min_level = quiet); ([string(l.message) for l in r[1]], r[2]))
    # `_family_bootstrap` with scripted refits: `raws[b]` is what the refit of draw b returns.
    function scripted(raws)
        b = 0
        ad = GLLVModels._FamilyCI([0.0], θ -> 0.0, ["a"], [:linear], rng -> zeros(1, 1), Yb -> raws[b += 1])
        warnings(() -> GLLVModels._family_bootstrap(ad, [1], 0.95, length(raws), 1, false))
    end
    good = (θ = [1.0], converged = true, loglik = 0.0, no_maximum = Int[])
    stopped = (θ = [1.0], converged = false, loglik = 0.0, no_maximum = Int[])
    nomax(sp...) = (θ = [1.0], converged = false, loglik = 0.0, no_maximum = Int[sp...])
    msgs, r = scripted(vcat(fill(good, 20), fill(nomax(2), 2), fill(nomax(5), 11), [nomax(2, 5)], fill(stopped, 6)))
    @test r.n_converged == 20
    @test length(msgs) == 1
    @test occursin("20 of 40 draws were kept. 14 were left out because", msgs[1])
    # The species with the most such draws comes first.
    @test occursin("in brackets): 5 (12), 2 (3). In 6 more the refit failed or did not converge.", msgs[1])
    # Fewer than 10 kept: the bounds are NaN and the warning says so.
    msgs, r = scripted(vcat(fill(good, 9), [nomax(1)]))
    @test isnan(r.lower[1]) && r.n_converged == 9
    @test length(msgs) == 1
    @test occursin("9 of 10 draws were kept. At least 10 are needed, so every bound is NaN. 1 was left out because", msgs[1])
    @test occursin("in brackets): 1 (1). Intervals from", msgs[1])
    # At most ten species are named, and nothing is printed when no draw is of this kind.
    msgs, _ = scripted(vcat(fill(good, 10), [nomax(1:12...)]))
    @test occursin("10 (1) and 2 more. ", only(msgs)) && !occursin("11 (1)", only(msgs))
    @test isempty(scripted(vcat(fill(good, 10), fill(stopped, 3), [nothing, [1.0]]))[1])

    # A real fit with a rare species (two positive values). The draws come from StableRNGs, so
    # they are the same on every Julia version. Each refit is silent, its numbers and verdict
    # are those of a direct fit (which warns), and the call prints one warning.
    rng = StableRNG(7); n = 60
    Y = [rand(rng) < 0.7 ? exp(0.3t + 0.5 * randn(rng)) : 0.0 for t in 1:3, i in 1:n]
    Y[2, :] .= 0.0; Y[2, 4] = 1.3; Y[2, 9] = 2.2
    fit = fit_delta_lognormal_gllvm(Y; K = 0)
    @test fit.converged
    ad = GLLVModels._family_ci(fit, Y)
    draws = [ad.simulate(StableRNG(b)) for b in 1:30]
    single = [count(>(0), view(D, 2, :)) == 1 for D in draws]
    @test 3 <= count(single) <= 20
    nconv = 0
    for (D, one) in zip(draws, single)
        w, f = warnings(() -> fit_delta_lognormal_gllvm(D; K = 0))
        wr, raw = warnings(() -> ad.refit(D))
        @test any(m -> occursin("no finite maximum", m), w) == one
        @test isempty(wr)
        @test raw.no_maximum == (one ? [2] : Int[])
        @test raw.converged == f.converged && (!one || !f.converged)
        @test raw.loglik == f.loglik && raw.θ == vcat(f.βz, f.βc, GLLVModels.pack_lambda(f.Λc), log.(f.σ))
        nconv += f.converged
    end
    k = -1                                               # the first call is a probe of `simulate`
    ad30 = GLLVModels._FamilyCI(ad.θ, ad.nll, ad.names, ad.kinds, rng -> draws[max(k += 1, 1)], ad.refit)
    msgs, r = warnings(() -> GLLVModels._family_bootstrap(ad30, [1], 0.95, 30, 1, false))
    @test r.n_converged == nconv
    @test length(msgs) == 1
    @test occursin("$nconv of 30 draws were kept.", msgs[1])
    @test occursin("in brackets): 2 ($(count(single))).", msgs[1])

    # The public call, serial and threaded: one warning, and it gives `n_converged`.
    for parallel in (false, true)
        msgs, r = warnings(() -> confint(fit, Y; method = :bootstrap, n_boot = 40, seed = 3, parallel = parallel))
        msgs = filter(m -> occursin("no finite maximum", m), msgs)
        @test length(msgs) == 1
        @test occursin("$(r.n_converged) of 40 draws were kept.", only(msgs))
    end

    # `predictor = :shared`: the refit reports a draw whose search was still rising (species 3
    # as in the test set above, its values at its occurrence logit) and no other.
    Ys = copy(Y); n3 = count(>(0), view(Ys, 3, :))
    fs = fit_delta_lognormal_gllvm(Ys; K = 0, predictor = :shared)
    ads = GLLVModels._family_ci(fs, Ys)
    @test isempty(ads.refit(Ys).no_maximum)
    for i in 1:n
        Ys[3, i] > 0 && (Ys[3, i] = n3 / (n - n3))
    end
    w, raw = warnings(() -> ads.refit(Ys))
    @test isempty(w) && raw.no_maximum == [3] && !raw.converged
end
