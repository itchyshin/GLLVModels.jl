using DelimitedFiles, GLLVModels, Test

response_file, tree_file = ARGS[1:2]
oracles = ARGS[3:end]
@assert !isempty(oracles)
@assert realpath(pathof(GLLVModels)) == realpath(joinpath(@__DIR__, "..", "..", "src", "GLLVModels.jl"))
raw, headers = readdlm(response_file, ',', Any; header=true)
columns = NamedTuple{Tuple(Symbol.(vec(headers)))}(Tuple(collect.(eachcol(raw))))
wide = merge(columns, (; x=Float64.(columns.x), cluster=string.(columns.cluster)))
response_names = ["a", "b", "c", "d"]
long = (unit=repeat(wide.unit; inner=4), cluster=repeat(wide.cluster; inner=4),
        response=repeat(response_names; outer=length(wide.unit)), x=repeat(wide.x; inner=4),
        value=vec(permutedims(hcat(wide.a, wide.b, wide.c, wide.d))))
tree = strip(read(tree_file, String))
precision, tips = GLLVModels._phylo_latent_tree_precision(tree)
kernel_labels = sort(unique(wide.cluster))
rows = [findfirst(==(tip), tips)::Int for tip in kernel_labels]
A = GLLVModels._response_precision_covariance(precision.Q, precision.species_aug_id[rows])

@testset "Legacy relationship intercepts fit the same ordinary model" begin
    for family in (:phylo, :animal), mode in (:scalar, :unique), layout in (:wide, :long)
        marker = Symbol(family, "_", mode)
        provider = family === :phylo ? :tree : :A
        group_name = family === :phylo ? :species : :id
        group = layout === :wide ? :cluster : Expr(:kw, group_name, :cluster)
        alias = Expr(:call, marker, group, Expr(:kw, provider, provider))
        bar = layout === :wide ? :(1|cluster) : :(0+response|cluster)
        shared = mode === :scalar
        canonical = Expr(:call, Symbol(family, "_indep"), bar, Expr(:kw, provider, provider),
                         Expr(:kw, :common, shared))
        formula(term) = layout === :wide ? :(responses(a,b,c,d) ~ 1 + shared(x) + $term) :
                                           :(value ~ 0 + response + x + $term)
        data = layout === :wide ? wide : long
        options = (; unit=:unit, kernel_env=(; tree, A),
                   kernel_labels=family === :animal ? kernel_labels : nothing)
        pattern = Regex(string(marker, ".*compatibility syntax"))
        legacy = @test_logs (:warn, pattern) gllvm(formula(alias), data; options...)
        current = @test_logs gllvm(formula(canonical), data; options...)
        @test legacy.converged && current.converged
        @test only(legacy.sources).common == only(current.sources).common == shared
        @test loglikelihood(legacy) == loglikelihood(current)
        @test coef(legacy) == coef(current)
        @test only(legacy.trait_covariances) == only(current.trait_covariances)
        @test fitted(legacy) == fitted(current)
        for oracle in oracles
            path(kind) = joinpath(oracle, "$marker-$layout-$kind.tsv")
            numbers = vec(readdlm(path("fit"), Float64))
            @test nobs(legacy) == Int(numbers[1])
            @test loglikelihood(legacy) ≈ numbers[2] atol=2e-6 rtol=0
            @test coef(legacy) ≈ numbers[3:end] atol=2e-5 rtol=0
            @test only(legacy.trait_covariances) ≈ readdlm(path("covariance"), '\t', Float64) atol=2e-5 rtol=0
            @test fitted(legacy) ≈ vec(readdlm(path("means"), Float64)) atol=2e-5 rtol=0
        end
    end
end
