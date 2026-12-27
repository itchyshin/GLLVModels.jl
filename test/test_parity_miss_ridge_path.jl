# scorecard row miss_ridge_path — ridge_path() vs gllvmTMB oracle (refs #1649).
using GLLVModels, Test, DelimitedFiles

const _FIX = joinpath(@__DIR__, "fixtures")
const _τ_GRID = [0.5, 2.0, 8.0, Inf]

function _parity_close(a::Real, b::Real)
    abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))
end

function _parse_oracle_csv(path::AbstractString)
    lines = readlines(path)
    isempty(lines) && error("empty oracle $path")
    cols = [Symbol(replace(strip(h), "\"" => "")) for h in split(lines[1], ',')]
    rows = NamedTuple[]
    for line in lines[2:end]
        isempty(strip(line)) && continue
        vals = strip.(split(line, ','))
        length(vals) == length(cols) || error("oracle column mismatch at: $line")
        nt = NamedTuple{Tuple(cols)}(map(_parse_oracle_field, vals))
        push!(rows, nt)
    end
    return rows
end

function _parse_oracle_field(s::AbstractString)
    s == "NA" && return missing
    x = tryparse(Float64, s)
    x === nothing || return x
    return s
end

function _oracle_float(x)
    x === missing && return missing
    x isa Real && return Float64(x)
    return missing
end

@testset "miss_ridge_path: ridge_path vs gllvmTMB oracle" begin
    y = readdlm(joinpath(_FIX, "ridge_path_gaussian_y_p1.csv"), ',', Float64)
    traits = ["t1", "t2", "t3", "t4", "t5"]
    oracle_path = joinpath(_FIX, "ridge_path_miss_ridge_path_oracle.csv")
    isfile(oracle_path) || error("missing oracle — run test/fixtures/gen_ridge_path_miss_ridge_path.R")
    oracle = _parse_oracle_csv(oracle_path)
    jl = ridge_path(y; K = 2, tau = _τ_GRID, trait_names = traits,
        iterations = 500, g_tol = 1e-6, x_tol = 1e-8)

    @test length(jl.tau) == length(oracle)
    Δml = 0.0
    Δcm = 0.0
    Δll = 0.0

    for row in oracle
        τ = Float64(row.tau)
        tr = string(row.trait)
        j = findfirst(k -> jl.tau[k] ≈ τ && jl.trait[k] == tr, eachindex(jl.tau))
        @test j !== nothing
        rv = _oracle_float(row.max_loading)
        if rv === missing
            @test ismissing(jl.max_loading[j])
        else
            jvf = Float64(jl.max_loading[j])
            Δml = max(Δml, abs(jvf - rv))
            @test _parity_close(jvf, rv)
        end
        rv = _oracle_float(row.communality)
        if rv === missing
            @test ismissing(jl.communality[j])
        else
            jvf = Float64(jl.communality[j])
            Δcm = max(Δcm, abs(jvf - rv))
            @test _parity_close(jvf, rv)
        end
        rv = _oracle_float(row.logLik_at_map)
        if rv === missing
            @test ismissing(jl.logLik_at_map[j])
        else
            jvf = Float64(jl.logLik_at_map[j])
            Δll = max(Δll, abs(jvf - rv))
            @test _parity_close(jvf, rv)
        end
        rc = row.convergence
        jc = jl.convergence[j]
        if rc === missing
            @test ismissing(jc)
        else
            @test jc == Int(rc)
        end
    end

    println("── miss_ridge_path max |Δ| ──")
    println("  max_loading: ", Δml)
    println("  communality: ", Δcm)
    println("  logLik_at_map: ", Δll)
end

@testset "finite loading_ridge refuses non-J1 routes" begin
    # p × n with n ≥ p, so the refusal is the route gate and not the n < p error.
    y = [0.2 -0.1 0.4 0.1;
         -0.3 0.5 0.0 -0.2;
         0.1 0.2 -0.4 0.3]
    Σ = [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
    X = reshape([1.0, 0.0, -1.0, 0.5, 0.2, -0.4, 0.3, 0.1, -0.2, 0.6, 0.0, 0.4], 3, 4, 1)
    routes = [
        (X_lv = ones(4, 1),),
        (K_phy = 1, Σ_phy = Σ),
        (has_phy_unique = true, Σ_phy = Σ),
        (K_W = 1,),
        (has_diag = true,),
        (X = X,),
    ]
    for kw in routes
        e = try
            fit_gaussian_gllvm(y; K = 1, loading_ridge = 1.0, kw...)
            nothing
        catch err
            err isa InterruptException && rethrow()
            err
        end
        @test e isa ArgumentError
        @test occursin("finite loading_ridge", e.msg)
        e = try
            ridge_path(y; K = 1, tau = [1.0], kw...)
            nothing
        catch err
            err isa InterruptException && rethrow()
            err
        end
        @test e isa ArgumentError
        @test occursin("finite loading_ridge", e.msg)
    end
end