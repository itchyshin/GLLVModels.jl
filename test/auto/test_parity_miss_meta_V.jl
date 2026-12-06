using Test
using GLLVModels
using LinearAlgebra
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
