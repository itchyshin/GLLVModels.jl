using Test
using GLLVModels
using LinearAlgebra
using ForwardDiff
using TOML

const _FIXTURE = joinpath(@__DIR__, "..", "fixtures", "parity_miss_meta_V", "block_V_fixture.toml")

# Scorecard comparator for coefficients. Same rule for every V entry.
_scorecard_close(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _max_abs_rel(got::AbstractMatrix, expected::AbstractMatrix)
    max_abs = 0.0
    max_rel = 0.0
    for i in eachindex(got, expected)
        d = abs(got[i] - expected[i])
        scale = max(abs(got[i]), abs(expected[i]))
        rel = scale == 0 ? 0.0 : d / scale
        max_abs = max(max_abs, d)
        max_rel = max(max_rel, rel)
    end
    return max_abs, max_rel
end

function _call_block_V(case)
    study = if case["study_type"] == "integer"
        Int[Int(x) for x in case["study"]]
    else
        String[string(x) for x in case["study"]]
    end
    sampling_var = Float64[Float64(x) for x in case["sampling_var"]]
    kind = case["rho_kind"]
    if kind == "default"
        return block_V(study, sampling_var)
    elseif kind == "scalar"
        return block_V(study, sampling_var; rho_within = Float64(only(case["rho_values"])))
    elseif kind == "named"
        names = String[string(x) for x in case["rho_names"]]
        values = Float64[Float64(x) for x in case["rho_values"]]
        rho = NamedTuple{Tuple(Symbol.(names))}(Tuple(values))
        return block_V(study, sampling_var; rho_within = rho)
    else
        error("unknown rho_kind $(kind)")
    end
end

@testset "miss_meta_V markers" begin
    V = [1.0 0.0; 0.0 1.0]
    # TestLogger records every warning, so it does not apply @warn maxlog.
    @test_logs (:warn, r"meta_V") meta_known_V(V)
    marker = meta_V(V)
    @test marker isa MetaVTerm
    @test marker.type == "exact"
    @test meta_known_V(V).type == "exact"
    @test sprint(show, marker) == "meta_V(type = \"exact\")"
    @test_throws ArgumentError meta_V(V; type = "proportional")
    @test_throws ArgumentError meta_V(V; type = "banana")
    @test_throws TypeError meta_V(V; type = :exact)
end

@testset "miss_meta_V block_V vs gllvmTMB fixture" begin
    data = TOML.parsefile(_FIXTURE)
    @test data["comparator"] == "abs(a-b) <= 1e-6 + 1e-4*max(abs(a), abs(b))"
    worst_abs = 0.0
    worst_rel = 0.0
    worst_id = ""
    for case in data["case"]
        got = _call_block_V(case)
        n = Int(case["n"])
        expected = reshape(Float64[Float64(x) for x in case["V"]], n, n)
        @test size(got) == (n, n)
        max_abs, max_rel = _max_abs_rel(got, expected)
        if max_abs > worst_abs
            worst_abs = max_abs
            worst_rel = max_rel
            worst_id = case["id"]
        end
        @test all(_scorecard_close(got[i], expected[i]) for i in eachindex(got, expected))
    end
    @info "miss_meta_V block_V fixture" worst_case = worst_id max_abs = worst_abs max_rel = worst_rel
    @test worst_abs == 0.0 || worst_abs < 1e-12
end

@testset "miss_meta_V block_V closed form and refusals" begin
    study = ["s1", "s1", "s2", "s2"]
    var = [0.04, 0.04, 0.09, 0.09]
    V = block_V(study, var, 0.5)
    # Same cells as gllvmTMB tests/testthat/test-block-V.R (tolerance 1e-12).
    @test isapprox(V[1, 2], 0.02; atol = 1e-12)
    @test isapprox(V[2, 1], 0.02; atol = 1e-12)
    @test isapprox(V[3, 4], 0.045; atol = 1e-12)
    @test V[1, 3] == 0.0
    @test V[2, 4] == 0.0
    @test all(isapprox.(block_V(study, var; rho_within = 0), Matrix(Diagonal(var)); atol = 1e-12))
    @test isapprox(block_V([:s1, :s1], [0.04, 0.04]; rho_within = 0.5)[1, 2], 0.02; atol = 1e-12)
    rho = Dict("s1" => 0.2, "s2" => 0.8)
    @test isapprox(block_V(study, var; rho_within = rho)[1, 2], 0.2 * 0.04; atol = 1e-12)
    @test isapprox(block_V(study, var; rho_within = ["s1" => 0.2, "s2" => 0.8])[3, 4], 0.8 * 0.09; atol = 1e-12)

    @test_throws ArgumentError block_V(["a", "a", "b"], [0.1, 0.2])
    @test_throws ArgumentError block_V(["a", "b"], [0.1, -0.05])
    @test_throws ArgumentError block_V(["a", "b"], [0.1, 0.1]; rho_within = 1.0)
    @test_throws ArgumentError block_V(["a", "b"], [0.1, 0.1]; rho_within = -1.0)
    @test_throws ArgumentError block_V(["a", "a", "b", "b"], [0.1, 0.1, 0.2, 0.2]; rho_within = (a = 0.5,))
    @test_throws ArgumentError block_V(["a", "a", missing, "b"], [0.1, 0.2, 0.3, 0.4])
    @test_throws ArgumentError block_V(["a", "a", "b"], [0.1, missing, 0.3])
    @test_throws ArgumentError block_V(["a", "a", "b"], [0.1, 0.2, 0.3]; rho_within = NaN)
    @test_throws ArgumentError block_V(fill("s1", 3), [0.04, 0.05, 0.06]; rho_within = -0.9)
    @test_throws ArgumentError block_V(fill("s1", 3), [0.04, 0.05, 0.06]; rho_within = -0.5)
    @test block_V(fill("s1", 4), fill(0.05, 4); rho_within = -0.3) |> isposdef
    @test_throws ArgumentError block_V(["a", "b", "b", "b"], fill(0.05, 4); rho_within = -0.9)
    err = try
        block_V(fill("s1", 3), [0.04, 0.05, 0.06]; rho_within = -0.5)
        ""
    catch e
        e isa ArgumentError ? e.msg : ""
    end
    @test occursin("positive-definite", err)
end

const _FIT_FIXTURE = joinpath(@__DIR__, "..", "fixtures", "parity_miss_meta_V", "known_v_fit_fixture.toml")

function _vec64(xs)
    return Float64[Float64(x) for x in xs]
end

function _fit_known_v_case(case)
    n = Int(case["n"])
    q = Int(case["q"])
    y = _vec64(case["y"])
    X = reshape(_vec64(case["X"]), n, q)
    V = reshape(_vec64(case["V"]), n, n)
    marker = case["marker"] == "meta_known_V" ? meta_known_V(V) : meta_V(V)
    fit = GLLVModels._fit_gaussian_known_v(y, X, V, marker)
    return fit, y, X, V
end

function _quantity_gap(got, expected)
    d = abs(got - expected)
    scale = max(abs(got), abs(expected))
    rel = scale == 0 ? 0.0 : d / scale
    return d, rel
end

@testset "miss_meta_V known-V Gaussian fit vs gllvmTMB" begin
    data = TOML.parsefile(_FIT_FIXTURE)
    @test data["comparator"] == "abs(a-b) <= 1e-6 + 1e-4*max(abs(a), abs(b))"
    @test data["ridge"] == 1e-8
    @test data["estimator"] == "ml"
    @test data["integration"] == "laplace"
    worst_abs = 0.0
    worst_rel = 0.0
    worst_what = ""
    for case in data["case"]
        fit, y, X, V = _fit_known_v_case(case)
        @test fit.converged
        @test fit.marker_type == "exact"
        @test case["pdHess"] == true
        beta = _vec64(case["beta"])
        se_beta = _vec64(case["se_beta"])
        @test length(fit.beta) == length(beta)
        quantities = Tuple{String,Float64,Float64}[]
        for j in eachindex(beta)
            push!(quantities, ("$(case["id"]) beta[$j]", fit.beta[j], beta[j]))
            push!(quantities, ("$(case["id"]) se_beta[$j]", fit.se_beta[j], se_beta[j]))
        end
        push!(quantities, ("$(case["id"]) sigma2", fit.sigma2, Float64(case["sigma2"])))
        push!(quantities, ("$(case["id"]) se_log_sigma", fit.se_log_sigma, Float64(case["se_log_sigma"])))
        push!(quantities, ("$(case["id"]) se_sigma2", fit.se_sigma2, Float64(case["se_sigma2"])))
        push!(quantities, ("$(case["id"]) loglik", fit.loglik, Float64(case["loglik"])))
        for (label, got, expected) in quantities
            d, rel = _quantity_gap(got, expected)
            if d > worst_abs
                worst_abs = d
                worst_rel = rel
                worst_what = label
            end
            @test _scorecard_close(got, expected)
        end
        # Both markers select the same marginal on identical data.
        other = case["marker"] == "meta_known_V" ? meta_V(V) : meta_known_V(V)
        again = GLLVModels._fit_gaussian_known_v(y, X, V, other)
        @test again.beta == fit.beta
        @test again.sigma2 == fit.sigma2
        @test again.loglik == fit.loglik
    end
    @info "miss_meta_V known-V fit" worst = worst_what max_abs = worst_abs max_rel = worst_rel
end

@testset "miss_meta_V known-V fit refusals" begin
    y = [0.2, -0.1, 0.4]
    X = [1.0 0.0; 1.0 0.0; 0.0 1.0]
    V = Matrix{Float64}(I, 3, 3)
    marker = meta_V(V)
    @test_throws ArgumentError GLLVModels._fit_gaussian_known_v(y, X, V[1:2, 1:2], marker)
    @test_throws ArgumentError GLLVModels._fit_gaussian_known_v([0.2, -0.1], X, V, marker)
    @test_throws ArgumentError GLLVModels._fit_gaussian_known_v([0.2, NaN, 0.4], X, V, marker)
    bad = copy(V)
    bad[1, 2] = 0.5
    @test_throws ArgumentError GLLVModels._fit_gaussian_known_v(y, X, bad, marker)
    singular = [1.0 0.0; 1.0 0.0]
    @test_throws ArgumentError GLLVModels._fit_gaussian_known_v(y[1:2], singular, Matrix{Float64}(I, 2, 2), meta_V(V))
    indefinite = [-1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
    @test_throws ArgumentError GLLVModels._fit_gaussian_known_v(y, X, indefinite, marker)
end

@testset "miss_meta_V Poisson known-V Laplace" begin
    y = [1.0, 3.0, 0.0, 2.0]
    X = [1.0 0.0; 1.0 0.0; 0.0 1.0; 0.0 1.0]
    V = Matrix{Float64}(0.25I, 4, 4)
    marker = meta_V(V)
    fit = GLLVModels._fit_poisson_known_v(y, X, V, marker)
    @test fit.converged
    @test fit.marker_type == "exact"
    @test length(fit.beta) == 2
    @test all(isfinite, fit.se_beta)
    again = GLLVModels._fit_poisson_known_v(y, X, V, meta_known_V(V))
    @test again.beta == fit.beta
    @test again.loglik == fit.loglik
    # The mode of the joint satisfies V⁻¹ e = y − μ. Check that on the fitted β.
    n = length(y)
    Vridge = copy(V)
    for i in 1:n
        Vridge[i, i] += 1e-8
    end
    Vinv = inv(Vridge)
    e, mu, _, ok = GLLVModels._poisson_known_v_mode(fit.beta, y, X, Vinv)
    @test ok
    @test norm(Vinv * e - (y - mu)) < 1e-8
    # Observed Hessian of the Laplace objective agrees with a central difference.
    logdetV = logdet(cholesky(Symmetric(Vridge)))
    objective = beta -> GLLVModels._poisson_known_v_nll(beta, y, X, Vinv, logdetV)
    H = ForwardDiff.hessian(objective, fit.beta)
    h = 1e-5
    Hfd = zeros(2, 2)
    for j in 1:2
        for i in 1:2
            pp = copy(fit.beta); pm = copy(fit.beta); mp = copy(fit.beta); mm = copy(fit.beta)
            pp[i] += h; pp[j] += h
            pm[i] += h; pm[j] -= h
            mp[i] -= h; mp[j] += h
            mm[i] -= h; mm[j] -= h
            Hfd[i, j] = (objective(pp) - objective(pm) - objective(mp) + objective(mm)) / (4 * h * h)
        end
    end
    @test maximum(abs, H - Hfd) < 1e-4
    @test_throws ArgumentError GLLVModels._fit_poisson_known_v([1.0, -1.0, 0.0, 2.0], X, V, marker)
    @test_throws ArgumentError GLLVModels._fit_poisson_known_v([1.0, 1.5, 0.0, 2.0], X, V, marker)
    @test_throws ArgumentError GLLVModels._fit_poisson_known_v(y, X, V[1:2, 1:2], marker)
end

@testset "miss_meta_V exact-pair sigma fixed at 0" begin
    # One unit, one trait, both kernels scalar. No 1e-8 ridge on V.
    y = [0.0]
    X = reshape([1.0], 1, 1)
    K = reshape([1.0], 1, 1)
    V = reshape([0.1], 1, 1)
    beta = [0.0]
    theta = [0.5, 0.5]
    psi = [0.2, 0.3]
    # var = (0.25 + 0.2) + (0.25 + 0.3) + 0.1
    var = 1.1
    expected = 0.5 * (log(2π) + log(var))
    got = GLLVModels._exact_pair_marginal_nll(
        beta, theta, psi, y, X, [1], [1], K, K, V)
    @test isapprox(got, expected; atol=1e-12)
    ridged = GLLVModels._exact_pair_marginal_nll(
        beta, theta, psi, y, X, [1], [1], K, K, V .+ 1e-8)
    @test abs(got - ridged) > 1e-12
    bare = GLLVModels._exact_pair_marginal_nll(
        beta, theta, psi, y, X, [1], [1], K, K, nothing)
    @test isapprox(bare, 0.5 * (log(2π) + log(1.0)); atol=1e-12)

    # Two units, one trait, off-diagonal from the phy kernel only.
    Kphy = [1.0 0.4; 0.4 1.0]
    Ktip = [1.0 0.0; 0.0 1.0]
    y2 = [0.2, -0.1]
    X2 = [1.0; 1.0;;]
    theta2 = [0.8, 0.0]
    psi2 = [0.3, 0.5]
    V2 = Matrix{Float64}(0.05I, 2, 2)
    # Σ = (0.64+0.3) Kphy + (0+0.5) Ktip + V
    Σ = 0.94 * Kphy + 0.5 * Ktip + V2
    C = cholesky(Symmetric(Σ))
    manual = 0.5 * (2 * log(2π) + logdet(C) + dot(y2, C \ y2))
    @test isapprox(
        GLLVModels._exact_pair_marginal_nll(
            [0.0], theta2, psi2, y2, X2, [1, 2], [1, 1], Kphy, Ktip, V2),
        manual; atol=1e-12)

    @test_throws ArgumentError GLLVModels._fit_gaussian_exact_pair(
        y2, X2, [1, 1], [1, 1], Kphy, Ktip, V2, meta_V(V2))
    bad = GLLVModels._exact_pair_marginal_nll(
        [0.0], theta2, [-0.1, 0.5], y2, X2, [1, 2], [1, 1], Kphy, Ktip, V2)
    @test bad == 1e20
    asym = copy(Kphy)
    asym[1, 2] = 0.9
    @test_throws ArgumentError GLLVModels._fit_gaussian_exact_pair(
        y2, X2, [1, 2], [1, 1], asym, Ktip)
    indefinite = [-1.0 0.0; 0.0 0.05]
    @test_throws ArgumentError GLLVModels._fit_gaussian_exact_pair(
        y2, X2, [1, 2], [1, 1], Kphy, Ktip, indefinite, meta_V(indefinite))

    # Two observations and five free parameters: the Hessian is singular, so
    # `converged` stays false. The gllvmTMB fixture below pins the marginal
    # likelihood at the reported parameter vector.
    fit = GLLVModels._fit_gaussian_exact_pair(
        y2, X2, [1, 2], [1, 1], Kphy, Ktip, V2, meta_V(V2))
    @test fit.sigma_eps == 0.0
    @test fit.marker_type == "exact"
    @test isfinite(fit.loglik)
    @test all(fit.psi .> 0)
    other = GLLVModels._fit_gaussian_exact_pair(
        y2, X2, [1, 2], [1, 1], Kphy, Ktip, V2, meta_known_V(V2))
    @test other.loglik == fit.loglik
    @test other.beta == fit.beta
end

const _POISSON_FIXTURE = joinpath(@__DIR__, "..", "fixtures", "parity_miss_meta_V", "poisson_known_v_fixture.toml")
const _EXACT_FIXTURE = joinpath(@__DIR__, "..", "fixtures", "parity_miss_meta_V", "exact_pair_fixture.toml")

function _fit_poisson_case(case)
    n = Int(case["n"])
    q = Int(case["q"])
    y = _vec64(case["y"])
    X = reshape(_vec64(case["X"]), n, q)
    V = reshape(_vec64(case["V"]), n, n)
    marker = case["marker"] == "meta_known_V" ? meta_known_V(V) : meta_V(V)
    fit = GLLVModels._fit_poisson_known_v(y, X, V, marker)
    return fit, y, X, V
end

@testset "miss_meta_V Poisson known-V Laplace vs gllvmTMB" begin
    data = TOML.parsefile(_POISSON_FIXTURE)
    @test data["comparator"] == "abs(a-b) <= 1e-6 + 1e-4*max(abs(a), abs(b))"
    @test data["ridge"] == 1e-8
    @test data["family"] == "poisson"
    @test data["link"] == "log"
    @test data["integration"] == "laplace"
    @test data["estimator"] == "ml"
    @test data["gllvmTMB_sha"] == "79f276a56ed3c2c48fadc38c96e6e0feb514a668"
    worst_abs = 0.0
    worst_rel = 0.0
    worst_what = ""
    for case in data["case"]
        fit, y, X, V = _fit_poisson_case(case)
        @test fit.converged
        @test fit.marker_type == "exact"
        @test case["pdHess"] == true
        @test case["link"] == "log"
        beta = _vec64(case["beta"])
        se_beta = _vec64(case["se_beta"])
        quantities = Tuple{String,Float64,Float64}[]
        for j in eachindex(beta)
            push!(quantities, ("$(case["id"]) beta[$j]", fit.beta[j], beta[j]))
            push!(quantities, ("$(case["id"]) se_beta[$j]", fit.se_beta[j], se_beta[j]))
        end
        push!(quantities, ("$(case["id"]) loglik", fit.loglik, Float64(case["loglik"])))
        for (label, got, expected) in quantities
            d, rel = _quantity_gap(got, expected)
            if d > worst_abs
                worst_abs = d
                worst_rel = rel
                worst_what = label
            end
            @test _scorecard_close(got, expected)
        end
        other = case["marker"] == "meta_known_V" ? meta_V(V) : meta_known_V(V)
        again = GLLVModels._fit_poisson_known_v(y, X, V, other)
        @test again.beta == fit.beta
        @test again.loglik == fit.loglik
    end
    @info "miss_meta_V Poisson known-V" worst = worst_what max_abs = worst_abs max_rel = worst_rel
end

function _exact_pair_case(case)
    n = Int(case["n"])
    q = Int(case["q"])
    n_unit = Int(case["n_unit"])
    y = _vec64(case["y"])
    X = reshape(_vec64(case["X"]), n, q)
    V = reshape(_vec64(case["V"]), n, n)
    unit_id = Int[Int(x) for x in case["unit_id"]]
    trait_id = Int[Int(x) for x in case["trait_id"]]
    K_phy = reshape(_vec64(case["K_phy"]), n_unit, n_unit)
    K_tip = reshape(_vec64(case["K_tip"]), n_unit, n_unit)
    return y, X, V, unit_id, trait_id, K_phy, K_tip
end

@testset "miss_meta_V exact-pair marginal vs gllvmTMB" begin
    # The pin is the marginal log-likelihood at gllvmTMB's reported
    # (beta, theta, psi). nlminb and LBFGS do not land on the same point
    # when some psi sit on the boundary 0, so coefficients and SEs from a
    # fresh Julia start are not asserted.
    data = TOML.parsefile(_EXACT_FIXTURE)
    @test data["comparator"] == "abs(a-b) <= 1e-6 + 1e-4*max(abs(a), abs(b))"
    @test data["ridge"] == 0
    @test data["known_sigma_eps"] == 0
    @test data["estimator"] == "ml"
    @test data["gllvmTMB_sha"] == "79f276a56ed3c2c48fadc38c96e6e0feb514a668"
    worst_abs = 0.0
    worst_rel = 0.0
    worst_what = ""
    logliks = Float64[]
    for case in data["case"]
        y, X, V, unit_id, trait_id, K_phy, K_tip = _exact_pair_case(case)
        @test case["sigma_eps"] == 0
        @test case["pdHess"] == true
        @test case["known_sigma_eps"] == 0
        nll = GLLVModels._exact_pair_marginal_nll(
            _vec64(case["beta"]), _vec64(case["theta"]), _vec64(case["psi"]),
            y, X, unit_id, trait_id, K_phy, K_tip, V)
        loglik = -nll
        push!(logliks, loglik)
        label = "$(case["id"]) loglik"
        d, rel = _quantity_gap(loglik, Float64(case["loglik"]))
        if d > worst_abs
            worst_abs = d
            worst_rel = rel
            worst_what = label
        end
        @test _scorecard_close(loglik, Float64(case["loglik"]))
    end
    @test logliks[1] == logliks[2]
    @info "miss_meta_V exact-pair marginal" worst = worst_what max_abs = worst_abs max_rel = worst_rel
end

@testset "miss_meta_V scaled blocks vs gllvmTMB fixture" begin
    scale = 2.0^30
    for case in TOML.parsefile(_FIXTURE)["case"]
        scaled = copy(case)
        scaled["sampling_var"] = scale .* Float64.(case["sampling_var"])
        got = _call_block_V(scaled)
        expected = scale .* reshape(Float64.(case["V"]), size(got))
        @test issymmetric(got)
        @test all(_scorecard_close(a, b) for (a, b) in zip(got, expected))
    end
end
