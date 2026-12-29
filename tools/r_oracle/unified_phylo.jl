using DelimitedFiles, GLLVModels, Test

response_file, tree_file = ARGS[1:2]
oracles = ARGS[3:end]
@assert !isempty(oracles)
@assert realpath(pathof(GLLVModels)) == realpath(joinpath(@__DIR__, "..", "..", "src", "GLLVModels.jl"))
raw, headers = readdlm(response_file, ',', Any; header=true)
columns = NamedTuple{Tuple(Symbol.(vec(headers)))}(Tuple(collect.(eachcol(raw))))
wide = merge(columns, (; x=Float64.(columns.x), cluster=string.(columns.cluster)))
long = (unit=repeat(wide.unit; inner=4), cluster=repeat(wide.cluster; inner=4),
        response=repeat(["a", "b", "c", "d"]; outer=length(wide.unit)),
        x=repeat(wide.x; inner=4), value=vec(permutedims(hcat(wide.a, wide.b, wide.c, wide.d))))
tree = strip(read(tree_file, String))
precision, tips = GLLVModels._phylo_latent_tree_precision(tree)
kernel_labels = sort(unique(wide.cluster))
order = [findfirst(==(tip),tips)::Int for tip in kernel_labels]
A = GLLVModels._response_precision_covariance(precision.Q, precision.species_aug_id[order])

cases = (
    (:wide_scalar, :wide, :(phylo(1|cluster,tree=tree)), :(phylo_indep(1|cluster,tree=tree,common=true))),
    (:long_scalar, :long, :(phylo(1|cluster,mode="scalar",tree=tree)),
                         :(phylo_indep(0+response|cluster,tree=tree,common=true))),
    (:bare, :long, :(phylo(cluster,vcv=A)), :(phylo_indep(0+response|cluster,vcv=A,common=true))),
    (:indep, :long, :(phylo(0+response|cluster,mode="indep",tree=tree)),
                    :(phylo_indep(0+response|cluster,tree=tree))),
    (:diag, :long, :(phylo(0+response|cluster,mode=:diag,tree=tree)),
                   :(phylo_indep(0+response|cluster,tree=tree))),
    (:dep, :long, :(phylo(0+response|cluster,mode="dep",tree=tree)),
                  :(phylo_dep(0+response|cluster,tree=tree))),
    (:latent_default, :long, :(phylo(0+response|cluster,mode="latent",tree=tree)),
                             :(phylo_latent(cluster,tree=tree))),
    (:latent_two, :long, :(phylo(0+response|cluster,mode="latent",tree=tree,d=2)),
                         :(phylo_latent(cluster,tree=tree,d=2))),
    (:latent_unique, :long, :(phylo(0+response|cluster,mode="latent",tree=tree,unique=true)),
                            :(phylo_latent(cluster,tree=tree,unique=true))),
    (:phylo_scalar_bar, :long, :(phylo_scalar(0+response|cluster,tree=tree)),
                              :(phylo_indep(0+response|cluster,tree=tree,common=true))),
    (:phylo_unique_bar, :long, :(phylo_unique(0+response|cluster,tree=tree)),
                              :(phylo_indep(0+response|cluster,tree=tree))),
    (:animal_scalar_bar, :long, :(animal_scalar(0+response|cluster,A=A)),
                               :(animal_indep(0+response|cluster,A=A,common=true))),
    (:animal_unique_bar, :long, :(animal_unique(0+response|cluster,A=A)),
                               :(animal_indep(0+response|cluster,A=A))),
)

long_formula(term) = :(value ~ 0 + response + x + $term)
wide_formula(term) = :(responses(a,b,c,d) ~ 1 + shared(x) + $term)

@testset "Unified phylogenetic fitted modes and legacy bar spellings" begin
    for (name, layout, formula, replacement) in cases
        @testset "$name" begin
            data, make_formula = layout === :wide ? (wide,wide_formula) : (long,long_formula)
            args = (; unit=:unit, kernel_env=(; tree,A),
                    kernel_labels=name in (:bare,:animal_scalar_bar,:animal_unique_bar) ? kernel_labels : nothing)
            fit = gllvm(make_formula(formula), data; args...)
            current = gllvm(make_formula(replacement), data; args...)
            @test nobs(fit) == nobs(current) == 256
            @test loglikelihood(fit) == loglikelihood(current)
            @test coef(fit) == coef(current)
            @test only(fit.trait_covariances) == only(current.trait_covariances)
            @test fitted(fit) == fitted(current)
            for oracle in oracles
                path(kind) = joinpath(oracle, "$name-$kind.tsv")
                numbers = vec(readdlm(path("fit"), Float64))
                @test nobs(fit) == Int(numbers[1])
                @test loglikelihood(fit) ≈ numbers[2] atol=2e-6 rtol=0
                @test coef(fit) ≈ numbers[3:end] atol=2e-5 rtol=0
                @test only(fit.trait_covariances) ≈ readdlm(path("covariance"), '\t', Float64) atol=2e-5 rtol=0
                @test fitted(fit) ≈ vec(readdlm(path("means"), Float64)) atol=2e-5 rtol=0
            end
        end
    end
    for term in (:(phylo(0+response|cluster,tree=tree)),
                 :(phylo(1|cluster,mode="indep",tree=tree)),
                 :(phylo(0+response|cluster,mode="unknown",tree=tree)),
                 :(phylo(0+response|cluster,mode=missing,tree=tree)),
                 :(phylo(1+x|cluster,tree=tree)))
        @test_throws ArgumentError gllvm(long_formula(term), long; unit=:unit, kernel_env=(; tree))
    end
end
