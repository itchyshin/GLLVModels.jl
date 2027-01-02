using GLLVModels, Test, Distributions, LinearAlgebra

# miss_column_coef: IID Gaussian column_coef against a committed gllvmTMB fixture.
# Comparator: |a - b| <= 1e-6 + 1e-4 * max(|a|, |b|).

const _CC_FIX = normpath(joinpath(@__DIR__, "..", "fixtures", "column_coef"))

function _cc_split_csv(line::AbstractString)
    out = String[]
    buf = IOBuffer()
    quoted = false
    for c in line
        if c == '"'
            quoted = !quoted
        elseif c == ',' && !quoted
            push!(out, String(take!(buf)))
        else
            print(buf, c)
        end
    end
    push!(out, String(take!(buf)))
    return out
end

function _cc_rows(path::AbstractString)
    lines = filter(!isempty, readlines(path))
    body = [_cc_split_csv(line) for line in lines[2:end]]
    return body
end

function _cc_design()
    rows = _cc_rows(joinpath(_CC_FIX, "design.csv"))
    units = [parse(Int, r[1]) for r in rows]
    traits = [r[2] for r in rows]
    n = maximum(units)
    labels = unique(traits)
    p = length(labels)
    Y = Matrix{Float64}(undef, p, n)
    x = Vector{Float64}(undef, n)
    tindex = Dict(labels[t] => t for t in eachindex(labels))
    for r in rows
        i = parse(Int, r[1])
        t = tindex[r[2]]
        xi = parse(Float64, r[3])
        x[i] = xi
        Y[t, i] = parse(Float64, r[4])
    end
    return Y, x, labels
end

function _cc_estimates()
    rows = _cc_rows(joinpath(_CC_FIX, "estimates.csv"))
    out = Dict{String,Vector{NTuple{3,String}}}()
    for r in rows
        push!(get!(out, r[1], NTuple{3,String}[]), (r[2], r[3], r[4]))
    end
    return out
end

_cc_close(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _cc_cor(Σ::AbstractMatrix)
    d = sqrt.(diag(Σ))
    return Σ ./ (d * d')
end

const _CC_BARS = (
    ("slope_dep", :(0 + x | trait)),
    ("slope_indep", :(0 + x || trait)),
    ("both_dep", :(1 + x | trait)),
    ("both_indep", :(1 + x || trait)),
)

@testset "column_coef R parity (miss_column_coef)" begin
    Y, x, labels = _cc_design()
    oracle = _cc_estimates()
    max_abs = Ref(0.0)
    max_rel = Ref(0.0)
    worst = Dict{String,Float64}()
    function pin(a, b, quantity::AbstractString)
        da = abs(a - b)
        max_abs[] = max(max_abs[], da)
        denom = max(abs(a), abs(b))
        rel = denom == 0 ? 0.0 : da / denom
        max_rel[] = max(max_rel[], rel)
        worst[quantity] = max(get(worst, quantity, 0.0), da)
        @test _cc_close(a, b)
    end

    for (model, expr) in _CC_BARS
        rows = oracle[model]
        term = column_coef(expr)
        fit = fit_gaussian_column_coef(Y, x, term; column_labels=labels)
        @test fit.converged
        @test fit.gradient_norm <= 1e-8
        tab = column_coef(fit)
        @test tab.term == fit.fixed_names
        @test length(tab.Estimate) == length(tab.term) == length(tab.StdErr) == length(tab.status)
        for (quantity, name, value) in rows
            if quantity == "Estimate"
                j = findfirst(==(name), tab.term)
                @test j !== nothing
                pin(tab.Estimate[j], parse(Float64, value), "Estimate")
                pin(coef(fit)[j], parse(Float64, value), "Estimate")
            elseif quantity == "Std.Err"
                j = findfirst(==(name), tab.term)
                pin(tab.StdErr[j], parse(Float64, value), "Std.Err")
            elseif quantity == "status"
                j = findfirst(==(name), tab.term)
                @test tab.status[j] == value
            elseif quantity == "Sigma"
                ri, ci = split(name, ":")
                ir = findfirst(==(ri), fit.basis)
                ic = findfirst(==(ci), fit.basis)
                pin(fit.Sigma[ir, ic], parse(Float64, value), "Sigma")
            elseif quantity == "sigma_eps"
                pin(fit.sigma_eps, parse(Float64, value), "sigma_eps")
            elseif quantity == "logLik"
                pin(fit.loglik, parse(Float64, value), "logLik")
                pin(loglikelihood(fit), parse(Float64, value), "logLik")
            elseif quantity == "df"
                @test dof(fit) == Int(parse(Float64, value))
            elseif quantity == "nobs"
                @test nobs(fit) == Int(parse(Float64, value))
            elseif quantity == "part"
                es = extract_Sigma(fit; level=:column_coef)
                @test string(es.part) == value
                @test es.level === :column_coef
                @test es.rho === nothing
                @test es.rho_status == "not_applicable"
                @test es.K_rho === nothing
                @test es.source.type == "iid"
                @test es.source.grouping == "trait"
                @test es.source.labels == labels
                @test es.basis == fit.basis
                @test es.R ≈ _cc_cor(es.Sigma)
            elseif quantity == "basis"
                @test join(fit.basis, "|") == value
            elseif quantity == "rho_status"
                @test extract_Sigma(fit).rho_status == value
            elseif quantity == "formula"
                @test startswith(value, "column_coef(")
            else
                error("unhandled fixture quantity $quantity")
            end
        end
    end
    println("column_coef max_abs=$(max_abs[]) max_rel=$(max_rel[]) per_quantity_max_abs=$worst")

    @test_throws ArgumentError column_coef(:(x | trait))
    @test_throws ArgumentError column_coef(:(0 + x | trait); rho=1)
    @test_throws ArgumentError column_coef(:(1 + x + x | trait))
    @test_throws ArgumentError phylo_coef(:(0 + x | trait))
    @test_throws ArgumentError phylo_coef(:(0 + x | trait); tree=:t, vcv=ones(2, 2))
    @test_throws ArgumentError animal_coef(:(0 + x | trait))
    @test_throws ArgumentError animal_coef(:(0 + x | trait); pedigree=:p, rho=nothing)
    @test_throws ArgumentError kernel_coef(:(0 + x | trait), ones(2, 3))
    @test_throws ArgumentError kernel_coef(:(0 + x | trait), ones(2, 2); name=" ")
    @test_throws ArgumentError spatial_coef(:(0 + x | trait), nothing)
    @test_throws ArgumentError spatial_coef(:(0 + x | trait), :mesh; rho=0.4)

    phy = phylo_coef(:(1 + x | trait); vcv=ones(2, 2), rho=0.3)
    @test phy.helper === :phylo_coef && phy.source === :phylo
    @test phy.rho_mode === :fixed && phy.rho == 0.3
    @test phy.basis == ["(Intercept)", "x"]
    @test_throws ArgumentError fit_gaussian_column_coef(Y, x, phy; column_labels=labels)

    ani = animal_coef(:(0 + x || trait); A=ones(2, 2))
    @test ani.helper === :animal_coef && ani.correlated == false && ani.rho == 1.0
    ker = kernel_coef(:(0 + x | trait), [1.0 0.2; 0.2 1.0])
    @test ker.rho_mode === :estimated && ker.rho === nothing && ker.payload.name == "kernel"
    spa = spatial_coef(:(0 + x | trait), :mesh)
    @test spa.helper === :spatial_coef && spa.rho == 1.0 && spa.rho_mode === :fixed

    @test_throws ArgumentError fit_gaussian_column_coef(
        Y, x, column_coef(:(0 + x | trait)); family=Poisson(), column_labels=labels)
    @test_throws ArgumentError fit_gaussian_column_coef(
        Y, zeros(length(x)), column_coef(:(0 + x | trait)); column_labels=labels)
end

@testset "column_coef likelihood at the R fixture parameters" begin
    Y, x, _ = _cc_design()
    n = length(x)
    X = ones(n, 1)

    for rows in values(_cc_estimates())
        r = Dict((quantity, name) => value for (quantity, name, value) in rows)
        basis = split(r[("basis", "")], "|")
        Z = hcat((name == "(Intercept)" ? ones(n) : x for name in basis)...)
        Σ = [parse(Float64, r[("Sigma", "$i:$j")]) for i in basis, j in basis]
        β = [parse(Float64, r[("Estimate", "(Intercept)")])]
        σ = parse(Float64, r[("sigma_eps", "")])
        loglik = GLLVModels._column_coef_marginal_loglik(
            Y, X, Z, β, cholesky(Symmetric(Σ)).L, σ^2)
        @test _cc_close(loglik, parse(Float64, r[("logLik", "")]))
    end
end
