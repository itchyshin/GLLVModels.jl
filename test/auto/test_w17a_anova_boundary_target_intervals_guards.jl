module TestW17AAnovaBoundaryTargetIntervalsGuards

using Test
using Random
using LinearAlgebra
using GLLVModels

const GM = GLLVModels

# Small analytic objectives avoid optimizer, fixture and simulation dependencies.
_quadratic(x) = (x[1]^2 + 4x[2]^2) / 2
_positive(x) = exp(x[1])
_other_positive(x) = exp(x[2])
_constant(x) = one(x[1])
_target(name, value) = (name=name, value=value, transform=:log)
_targets() = [_target(:scale, _positive), _target("second", _other_positive)]

function _intervals(objective=_quadratic, theta=zeros(2), targets=_targets();
                    converged=true, kwargs...)
    return GM._marginal_target_intervals(objective, theta, targets;
        converged=converged, kwargs...)
end

@testset "W17A ANOVA, boundary inference and marginal interval guards" begin
    @testset "ANOVA: ordering and classification survive validation" begin
        rng = Random.Xoshiro(0x17a)
        npar = [0, 3, 5, 6]
        ll = [-12.0, -10.0, -8.0, -7.0]
        ranks = [0, 1, 2, 2]
        perm = randperm(rng, length(npar))
        t = GM._anova_core(npar[perm], ll[perm], ranks[perm], UInt8(3))
        @test t.npar == npar
        @test t.loglik == ll
        @test t.d == ranks
        @test t.deviance == -2 .* ll
        @test isequal(t.df, [missing, 3, 2, 1])
        @test isequal(t.LRT, [missing, 4.0, 4.0, 2.0])
        @test t.test == ["", "chibar (q=3)", "chibar (q=2)", "chisq"]
        @test ismissing(t.pvalue[1])
        @test t.pvalue[2] ≈ GM.chibar2_pvalue(4.0, 3)
        @test t.pvalue[3] ≈ GM.chibar2_pvalue(4.0, 2)
        @test t.pvalue[4] ≈ 0.15729920705028513 atol=1e-12
        @test occursin("APPROXIMATION", t.note[2])
        @test occursin("ASSUMED", t.note[4])
        @test occursin("Notes:", sprint(show, MIME"text/plain"(), t))
        @test sprint(show, t) == "GllvmAnovaTable(4 models)"

        plain = GM._anova_core([3, 5], [-10.0, -8.0], [1, 2], 3; test=:chisq)
        @test plain.test[2] == "chisq (requested)"
        @test plain.pvalue[2] ≈ exp(-2) atol=1e-12
        @test plain.pvalue[2] > t.pvalue[3]
        none = GM._anova_core(npar, ll, ranks, 3; test=:none)
        @test none.test == ["", "none", "none", "none"]
        @test all(ismissing, none.pvalue)
        @test isequal(none.LRT, t.LRT)

        # A finite negative improvement must not be silently rewritten.
        worse = GM._anova_core([1, 2], [-1.0, -2.0], [0, 1], 1)
        @test worse.LRT[2] == -2.0
        @test worse.pvalue[2] == 1.0
        tied = GM._anova_core([1, 2], [-1.0, -1.0], [1, 1], 1)
        @test tied.LRT[2] == 0.0
        @test tied.pvalue[2] == 1.0

        unknown = GM._anova_core([2, 4], [-3.0, -2.0], [1, 2])
        @test unknown.test[2] == "refused"
        @test ismissing(unknown.pvalue[2])
        @test occursin("could not be determined", unknown.note[2])
        partial = GM._anova_core([1, 2, 3], [-3.0, -2.0, -1.0], [missing, 1, 1], 3)
        @test partial.test == ["", "refused", "chisq"]
        @test ismissing(partial.pvalue[2])
        compound = GM._anova_core([2, 6], [-4.0, -2.0], [1, 2], 3)
        @test compound.test[2] == "refused"
        @test occursin("instead of", compound.note[2])
        @test ismissing(compound.pvalue[2])
        jumped = GM._anova_core([1, 6], [-4.0, -2.0], [0, 2], 3)
        @test jumped.test[2] == "refused"
        down = GM._anova_core([1, 3], [-4.0, -2.0], [2, 1], 3)
        @test down.test[2] == "refused"
    end

    @testset "ANOVA: malformed counts, ranks and numerical overflow" begin
        ll = [-2.0, -1.0]
        @test_throws ArgumentError GM._anova_core(Int[], Float64[], Int[])
        @test_throws ArgumentError GM._anova_core([1], [-1.0], [0], 1)
        @test_throws ArgumentError GM._anova_core([1, 2], ll, [0], 1)
        @test_throws ArgumentError GM._anova_core([1, 2], [-1.0], [0, 1], 1)
        @test_throws ArgumentError GM._anova_core([1, 1], ll, [0, 1], 1)
        @test_throws ArgumentError GM._anova_core([-1, 1], ll, [0, 1], 1)
        @test_throws ArgumentError GM._anova_core([false, true], ll, [0, 1], 1)
        too_big = big(typemax(Int)) + 1
        @test_throws ArgumentError GM._anova_core([big(1), too_big], ll, [0, 1], 1)
        @test_throws ArgumentError GM._anova_core([1, 2], ll, [0, 1], too_big)
        @test_throws ArgumentError GM._anova_core([1, 2], ll, [big(0), too_big])
        for p in (0, -1, true)
            @test_throws ArgumentError GM._anova_core([1, 2], ll, [0, 1], p)
        end
        for ranks in ([-1, 0], [0, 2], [0.0, 0.5], Any[0, NaN], Any[0, Inf],
                      Any[0, nothing], Any[0, "1"], Any[0, true])
            @test_throws ArgumentError GM._anova_core([1, 2], ll, ranks, 1)
        end
        @test_throws ArgumentError GM._anova_core([1, 2], ll, [0, 1], 1; test=:bogus)
        for bad in (NaN, Inf, -Inf), method in (:none, :chisq, :chibar)
            @test_throws ArgumentError GM._anova_core([1, 2], [bad, -1.0], [0, 1], 1; test=method)
            @test_throws ArgumentError GM._anova_core([1, 2], [-2.0, bad], [0, 0], 1; test=method)
        end
        @test_throws ArgumentError GM._anova_core([1, 2], [0.0, floatmax(Float64)], [0, 1], 1)
        # Both deviances are finite, but their difference is not.
        v = floatmax(Float64) / 3
        @test_throws ArgumentError GM._anova_core([1, 2], [-v, v], [0, 0], 1; test=:none)
        @test_throws ArgumentError GM._anova_core([1, 2], [big"1e400", big"2e400"], [0, 1], 1)
        @test GM._anova_core(UInt8[0, 1], Float32[-2, -1], UInt8[0, 1], UInt8(1)).df[2] == 1
    end

    @testset "Chi-bar mixture: exact small cases and large-q stability" begin
        @test GM.chibar2_pvalue(0, 1) === 1.0
        @test GM.chibar2_pvalue(-1.5, 3) === 1.0
        @test GM.chibar2_pvalue(-Inf, 2) === 1.0
        @test GM.chibar2_pvalue(Inf, 2) === 0.0
        @test_throws ArgumentError GM.chibar2_pvalue(NaN, 1)
        for q in (0, -1, false, true, big(typemax(Int)) + 1)
            @test_throws ArgumentError GM.chibar2_pvalue(0.0, q)
            @test_throws ArgumentError GM.chibar2_pvalue(2.0, q)
        end
        # At x=2, P(χ²₁ ≥ x) = erfc(1) and P(χ²₂ ≥ x) = exp(-1).
        s1 = 0.15729920705028513
        @test GM.chibar2_pvalue(2.0, 1) ≈ s1 / 2 atol=1e-13
        @test GM.chibar2_pvalue(2.0, UInt8(1)) ≈ s1 / 2 atol=1e-13
        @test GM.chibar2_pvalue(2.0, 2) ≈ s1 / 2 + exp(-1) / 4 atol=1e-13
        @test GM.chibar2_pvalue(1e-30, 3) ≈ 0.875 atol=1e-12
        @test GM.chibar2_pvalue(2.0, Int8(30)) ≈ GM.chibar2_pvalue(2.0, 30)
        for q in (67, 100, 1100, 20000)
            center = q / 2
            values = [GM.chibar2_pvalue(x, q) for x in (center / 2, center, center * 2)]
            @test all(x -> isfinite(x) && 0 <= x <= 1, values)
            @test values[1] > values[2] > values[3]
            @test 0.3 < values[2] < 0.7
            @test GM.chibar2_pvalue(1e-20, q) ≈ 1.0 atol=1e-12
        end
        # Independent BigInt-binomial reference, not the floating recurrence.
        q = 80
        reference = sum(Float64(binomial(big(q), j)) * 2.0^(-q) *
                        GM.ccdf(GM.Chisq(j), 40.0) for j in 1:q)
        @test GM.chibar2_pvalue(40.0, q) ≈ reference rtol=2e-13
        # A large clean ANOVA rank step uses the same stable mixture.
        tab = GM._anova_core([1, 81], [-30.0, -10.0], [0, 1], 80)
        @test tab.pvalue[2] ≈ reference rtol=2e-13
    end

    @testset "Variance LRT: widening and likelihood domain" begin
        r = GM.variance_lrt(-8.0, -10.0; n_boundary=UInt8(2))
        @test keys(r) == (:LRT, :pvalue, :n_boundary)
        @test r.LRT == 4.0
        @test r.n_boundary === UInt8(2)
        @test r.pvalue ≈ GM.chibar2_pvalue(4.0, 2)
        @test GM.variance_lrt(-10.0, -8.0).pvalue == 1.0
        @test GM.variance_lrt(-10.0, -8.0).LRT == -4.0
        @test GM.variance_lrt(1, 1).pvalue == 1.0
        @test GM.variance_lrt(Float16(1), Float16(-2)).LRT === 6.0
        wide = GM.variance_lrt(floatmax(Float32), -floatmax(Float32))
        @test isfinite(wide.LRT)
        @test wide.LRT == 4 * Float64(floatmax(Float32))
        @test wide.pvalue == 0.0
        @test GM.variance_lrt(big"-2.0", big"-1.0").LRT isa BigFloat
        # A zero-likelihood reduced model has a well-defined limiting LRT.
        limiting = GM.variance_lrt(-1.0, -Inf; n_boundary=UInt8(2))
        @test limiting.LRT === Inf
        @test limiting.pvalue === 0.0
        @test limiting.n_boundary === UInt8(2)
        @test GM.variance_lrt(-1.0f0, -Inf32).LRT === Inf
        @test GM.variance_lrt(big"-1.0", -Inf).LRT isa BigFloat
        @test_throws ArgumentError GM.variance_lrt(-1.0, -Inf; n_boundary=0)
        for bad in (NaN, Inf, -Inf)
            @test_throws ArgumentError GM.variance_lrt(bad, -1.0)
            @test_throws ArgumentError GM.variance_lrt(bad, -Inf)
        end
        for bad in (NaN, Inf)
            @test_throws ArgumentError GM.variance_lrt(-1.0, bad)
        end
        @test_throws ArgumentError GM.variance_lrt(floatmax(Float64), -floatmax(Float64))
        @test_throws ArgumentError GM.variance_lrt(-floatmax(Float64), floatmax(Float64))
        @test_throws ArgumentError GM.variance_lrt(-1.0, -2.0; n_boundary=0)
    end

    @testset "Variance profile: interior, boundary, exact roots and expansion" begin
        # For ℓ(v) = -(v-μ)^2/2 the 95% roots are μ ± 1.95996… .
        z = 1.959963984540054
        profile(v) = -(v - 3.0)^2 / 2
        ci = GM.profile_ci_variance(profile, 3.0, 0.0; tol=1e-9, upper_factor=1.1)
        @test keys(ci) == (:lower, :upper, :level, :at_boundary)
        @test ci.lower ≈ 3 - z atol=1e-7
        @test ci.upper ≈ 3 + z atol=1e-7
        @test ci.level == 0.95
        @test !ci.at_boundary
        @test ci.lower < 3 < ci.upper
        clamped = GM.profile_ci_variance(profile, 3.0, 0.0; lower=2.0, tol=1e-8)
        @test clamped.at_boundary
        @test clamped.lower == 2.0
        @test clamped.upper ≈ 3 + z atol=1e-6
        atzero = GM.profile_ci_variance(v -> -v^2 / 2, 0.0, 0.0; tol=1e-9)
        @test atzero.at_boundary
        @test atzero.lower == 0.0
        @test atzero.upper ≈ z atol=1e-7
        nearzero = GM.profile_ci_variance(v -> -(v - 0.01)^2 / 2, 0.01, 0.0;
            upper_factor=2, tol=1e-8)
        @test nearzero.at_boundary
        @test nearzero.upper ≈ 0.01 + z atol=1e-6
        narrower = GM.profile_ci_variance(profile, 3.0, 0.0; level=0.8)
        @test narrower.lower > ci.lower
        @test narrower.upper < ci.upper
        # Legitimate -Inf values at zero and beyond the finite support are
        # outside the confidence set, including at intermediate bisection points.
        bounded(v) = 0 < v < 6 ? profile(v) : -Inf
        bounded_ci = GM.profile_ci_variance(bounded, 3.0, 0.0; tol=1e-9)
        @test !bounded_ci.at_boundary
        @test bounded_ci.lower ≈ 3 - z atol=1e-7
        @test bounded_ci.upper ≈ 3 + z atol=1e-7
        expanded = GM.profile_ci_variance(bounded, 3.0, 0.0; upper_factor=1.1, tol=1e-9)
        @test expanded.lower ≈ bounded_ci.lower atol=1e-7
        @test expanded.upper ≈ bounded_ci.upper atol=1e-7
        # A log profile has a genuine singularity at zero, not a failed refit.
        logprofile(v) = iszero(v) ? -Inf : -log(v)^2 / 2
        logci = GM.profile_ci_variance(logprofile, 1.0, 0.0; tol=1e-9)
        @test !logci.at_boundary
        @test logci.lower ≈ exp(-z) atol=1e-7
        @test logci.upper ≈ exp(z) atol=1e-7
        @test GM._bisect_root(identity, 0.0, 2.0, 1e-7, 50) == 0.0
        @test GM._bisect_root(x -> x - 2, 0.0, 2.0, 1e-7, 50) == 2.0
        @test GM._bisect_root(x -> 2 - x, 1.0, 4.0, 1e-9, 60) ≈ 2.0 atol=1e-8
        @test GM._bisect_root(x -> iszero(x) ? -Inf : x - 1, 0.0, 2.0, 1e-9, 1) == 1.0
        @test GM._bisect_root(x -> x >= 3 ? -Inf : 2 - x, 0.0, 8.0, 1e-9, 10) == 2.0
        @test_throws ArgumentError GM._bisect_root(x -> x^2 + 1, 0.0, 2.0, 1e-6, 20)
        @test_throws ArgumentError GM._bisect_root(identity, 2.0, 1.0, 1e-6, 20)
        @test_throws ArgumentError GM._bisect_root(x -> x == 0 ? NaN : x, -1.0, 1.0, 1e-6, 20)
        @test_throws ArgumentError GM._bisect_root(x -> x == 0 ? Inf : x, -1.0, 1.0, 1e-6, 20)
        @test_throws ArgumentError GM._bisect_root(x -> x == 1 ? Inf : x, -1.0, 1.0, 1e-6, 20)
        @test_throws ArgumentError GM._bisect_root(x -> -Inf, 0.0, 1.0, 1e-6, 20)
        # Exhaustion must never silently return the next unverified midpoint.
        @test_throws ArgumentError GM._bisect_root(x -> x^2 - 2, 0.0, 2.0, 1e-12, 1)
        @test_throws ArgumentError GM.profile_ci_variance(profile, 3.0, 0.0; tol=1e-12, maxit=1)
        @test_throws ArgumentError GM.profile_ci_variance(v -> -v^2 / 2, 0.0, 0.0;
            tol=1e-12, maxit=1)
    end

    @testset "Variance profile: controls and failed refits" begin
        profile(v) = -(v - 1.0)^2
        for bad in (NaN, Inf, -Inf, -1.0)
            @test_throws ArgumentError GM.profile_ci_variance(profile, bad, 0.0)
            @test_throws ArgumentError GM.profile_ci_variance(profile, 1.0, 0.0; lower=bad)
        end
        for bad in (NaN, Inf, -Inf)
            @test_throws ArgumentError GM.profile_ci_variance(profile, 1.0, bad)
        end
        for bad in (NaN, Inf)
            @test_throws ArgumentError GM.profile_ci_variance(v -> bad, 1.0, 0.0)
            @test_throws ArgumentError GM.profile_ci_variance(v -> iszero(v) ? bad : profile(v), 1.0, 0.0)
            @test_throws ArgumentError GM.profile_ci_variance(v -> v > 2 ? bad : profile(v), 1.0, 0.0)
        end
        # -Inf is valid outside the set but inconsistent with a finite maximum at v̂.
        @test_throws ArgumentError GM.profile_ci_variance(v -> -Inf, 1.0, 0.0)
        # Overflow from finite inputs must not be interpreted as an explicit -Inf.
        extreme(v) = iszero(v) ? -floatmax(Float64) : floatmax(Float64)
        @test_throws ArgumentError GM.profile_ci_variance(extreme, 1.0, floatmax(Float64))
        @test_throws ArgumentError GM.profile_ci_variance(profile, 1.0, 0.0; lower=1.1)
        for bad in (0.0, 1.0, -0.1, 1.1, NaN, Inf)
            @test_throws ArgumentError GM.profile_ci_variance(profile, 1.0, 0.0; level=bad)
        end
        for bad in (0.0, 1.0, 0.5, -1.0, Inf, NaN)
            @test_throws ArgumentError GM.profile_ci_variance(profile, 1.0, 0.0; upper_factor=bad)
        end
        for bad in (0.0, -1.0, Inf, NaN)
            @test_throws ArgumentError GM.profile_ci_variance(profile, 1.0, 0.0; tol=bad)
        end
        for bad in (0, -1, true)
            @test_throws ArgumentError GM.profile_ci_variance(profile, 1.0, 0.0; maxit=bad)
        end
        @test_throws ArgumentError GM.profile_ci_variance(v -> missing, 1.0, 0.0)
        @test_throws ArgumentError GM.profile_ci_variance(v -> 0.0, 1.0, 0.0)
        @test_throws ArgumentError GM.profile_ci_variance(profile, 1.0, 100.0)
        @test_throws ArgumentError GM.profile_ci_variance(v -> v == 0 ? NaN : profile(v), 1.0, 0.0)
        @test_throws ArgumentError GM.profile_ci_variance(v -> v > 2 ? Inf : profile(v), 1.0, 0.0)
        @test_throws ArgumentError GM.profile_ci_variance(v -> 0.0, floatmax(Float64), 0.0)
        # Bad controls must not invoke an expensive refit callback.
        calls = Ref(0)
        counted(v) = (calls[] += 1; profile(v))
        @test_throws ArgumentError GM.profile_ci_variance(counted, 1.0, 0.0; tol=NaN)
        @test calls[] == 0
    end

    @testset "Marginal targets: finite coordinates and target contracts" begin
        for theta in (Float64[], [NaN, 0.0], [Inf, 0.0], [-Inf, 0.0],
                      Any[0.0, missing], Any[0.0, nothing], Any[0.0, "bad"],
                      ComplexF64[0, im], [big"1e400", big"0.0"])
            @test_throws ArgumentError _intervals(_quadratic, theta; converged=false)
        end
        for level in (0.0, 1.0, -1.0, 1.1, NaN, Inf)
            @test_throws ArgumentError _intervals(; level=level)
        end
        for tol in (0.0, -1.0, NaN, Inf)
            @test_throws ArgumentError _intervals(; gradient_tolerance=tol)
        end
        @test_throws ArgumentError _intervals(_quadratic, zeros(2),
            [_target(:same, _positive), _target("same", _other_positive)])
        for name in ("", "   ", Symbol(""), 17, nothing)
            @test_throws ArgumentError _intervals(_quadratic, zeros(2), [_target(name, _positive)])
        end
        @test_throws ArgumentError _intervals(_quadratic, zeros(2), [(name=:x, transform=:log)])
        @test_throws ArgumentError _intervals(_quadratic, zeros(2), [(name=:x, value=_positive)])
        @test_throws ArgumentError _intervals(_quadratic, zeros(2), [(value=_positive, transform=:log)])
        @test_throws ArgumentError _intervals(_quadratic, zeros(2), [_target(:x, 3.0)])
        @test_throws ArgumentError _intervals(_quadratic, zeros(2), [_target(:x, () -> 1.0)])
        @test_throws ArgumentError _intervals(_quadratic, zeros(2),
            [(name=:x, value=_positive, transform=:unsupported_w17a)]; converged=false)
    end

    @testset "Marginal targets: empty vectors retain fit and covariance diagnostics" begin
        targets = NamedTuple[]
        diagnostics = _intervals(_quadratic, zeros(2), targets)
        @test diagnostics.status === :available
        @test diagnostics.intervals isa AbstractVector
        @test isempty(diagnostics.intervals)
        @test diagnostics.gradient_norm ≈ 0.0 atol=1e-10
        @test diagnostics.condition_number ≈ 4.0 rtol=1e-3
        @test diagnostics.covariance ≈ Matrix(Diagonal([1.0, 0.25])) rtol=1e-3
        @test isposdef(Symmetric(diagnostics.covariance))
        calls = Ref(0)
        counted(x) = (calls[] += 1; _quadratic(x))
        notfit = _intervals(counted, zeros(2), targets; converged=false, structural_redundancy=true)
        @test notfit.status === :not_converged
        @test notfit.covariance === nothing
        @test isnan(notfit.gradient_norm)
        @test isnan(notfit.condition_number)
        @test isempty(notfit.intervals)
        redundant = _intervals(counted, zeros(2), targets; structural_redundancy=true)
        @test redundant.status === :nonidentifiable
        @test redundant.covariance === nothing
        @test isempty(redundant.intervals)
        @test calls[] == 0
        invalid = _intervals(x -> NaN, zeros(2), targets)
        @test invalid.status === :invalid_objective
        @test invalid.covariance === nothing
        @test isempty(invalid.intervals)
        nonstationary = _intervals(_quadratic, [1.0, 0.0], targets)
        @test nonstationary.status === :not_stationary
        @test nonstationary.gradient_norm ≈ 1.0 atol=1e-7
        @test nonstationary.covariance === nothing
        @test isempty(nonstationary.intervals)
        flat = _intervals(x -> 0.0, zeros(2), targets)
        @test flat.status === :invalid_curvature
        @test flat.gradient_norm ≈ 0.0 atol=1e-10
        @test flat.covariance === nothing
        @test isempty(flat.intervals)
    end

    @testset "Marginal targets: diagnostic precedence and failed objectives" begin
        calls = Ref(0)
        counted(x) = (calls[] += 1; _quadratic(x))
        notfit = _intervals(counted; converged=false, structural_redundancy=true)
        @test notfit.status === :not_converged
        @test notfit.covariance === nothing
        @test isnan(notfit.gradient_norm)
        @test isnan(notfit.condition_number)
        @test [t.name for t in notfit.intervals] == ["scale", "second"]
        @test all(t -> t.method === :unavailable && t.status === :not_converged &&
                       isnan(t.lower) && isnan(t.upper), notfit.intervals)
        redundant = _intervals(counted; structural_redundancy=true)
        @test redundant.status === :nonidentifiable
        @test redundant.covariance === nothing
        @test calls[] == 0
        for bad in (NaN, Inf, -Inf, missing, nothing, "bad")
            invalid = _intervals(x -> bad)
            @test invalid.status === :invalid_objective
            @test invalid.covariance === nothing
            @test all(t -> t.status === :invalid_objective, invalid.intervals)
        end
        badprobe = _intervals(x -> iszero(x[1]) ? 0.0 : NaN)
        @test badprobe.status === :invalid_objective
        badtype = _intervals(x -> iszero(x[1]) ? 0.0 : missing)
        @test badtype.status === :invalid_objective
        overflowprobe = _intervals(x -> 0.0, [floatmax(Float64), 0.0])
        @test overflowprobe.status === :invalid_objective
        nonstationary = _intervals(_quadratic, [1.0, 0.0])
        @test nonstationary.status === :not_stationary
        @test nonstationary.gradient_norm ≈ 1.0 atol=1e-7
        @test nonstationary.covariance === nothing
        for objective in (x -> 0.0, x -> -sum(abs2, x), x -> x[1]^2 - x[2]^2)
            failed = _intervals(objective)
            @test failed.status === :invalid_curvature
            @test failed.covariance === nothing
            @test failed.gradient_norm ≈ 0.0 atol=1e-10
        end
    end

    @testset "Marginal targets: analytic covariance and per-target availability" begin
        result = _intervals()
        @test result.status === :available
        @test result.gradient_norm ≈ 0.0 atol=1e-10
        @test result.condition_number ≈ 4.0 rtol=1e-3
        @test result.covariance ≈ Matrix(Diagonal([1.0, 0.25])) rtol=1e-3
        @test isposdef(Symmetric(result.covariance))
        @test length(result.intervals) == 2
        for (i, se) in enumerate((1.0, 0.5))
            ci = result.intervals[i]
            @test ci.status === :available
            @test ci.method === :transformed_wald
            @test ci.transform === :log
            @test ci.estimate ≈ 1.0
            @test ci.se_transformed ≈ se rtol=1e-3
            @test ci.lower ≈ exp(-1.959963984540054 * se) rtol=1e-3
            @test ci.upper ≈ exp(1.959963984540054 * se) rtol=1e-3
            @test ci.lower < ci.estimate < ci.upper
        end
        narrower = _intervals(; level=0.8)
        @test narrower.intervals[1].lower > result.intervals[1].lower
        @test narrower.intervals[1].upper < result.intervals[1].upper
        # Coordinate conversion must not modify the caller's storage.
        storage = Float32[7, 0, 0, 9]
        via_view = _intervals(_quadratic, @view(storage[2:3]))
        @test via_view.status === :available
        @test via_view.covariance ≈ result.covariance
        @test storage == Float32[7, 0, 0, 9]
        mixed = _intervals(_quadratic, zeros(2),
            [_target(:good, _positive), _target(:constant, _constant)])
        @test mixed.status === :partial
        @test mixed.covariance ≈ result.covariance
        @test mixed.intervals[1].status === :available
        @test mixed.intervals[2].status === :target_unavailable
        @test mixed.intervals[2].method === :unavailable
        @test isnan(mixed.intervals[2].lower)
        @test isnan(mixed.intervals[2].upper)
    end
end

end # module TestW17AAnovaBoundaryTargetIntervalsGuards
