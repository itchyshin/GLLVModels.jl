using DelimitedFiles, GLLVModels, LinearAlgebra, Test

@testset "Quoted animal covariance with an unobserved pedigree member" begin
    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    raw, names = readdlm(joinpath(assets, "phylo-indep-responses.csv"), ',', Any; header=true)
    columns = NamedTuple{Tuple(Symbol.(vec(names)))}(Tuple(collect.(eachcol(raw))))
    wide = merge(columns, (x=Float64.(columns.x), cluster=string.(columns.cluster)))
    labels = reverse(sort(unique(wide.cluster)))
    founders = length(labels) ÷ 2
    parents = labels[1:founders]
    ped = (id=labels, sire=[fill(missing, founders); parents],
           dam=[fill(missing, founders); reverse(parents)])
    Q, ordered_ids = GLLVModels._response_pedigree_precision(ped)
    kept = wide.cluster .!= first(labels)
    reduced = map(column -> column[kept], wide)
    long = (unit=repeat(reduced.unit; inner=4), cluster=repeat(reduced.cluster; inner=4),
            trait=repeat(["a", "b", "c", "d"]; outer=length(reduced.unit)),
            x=repeat(reduced.x; inner=4),
            value=vec(permutedims(hcat(reduced.a, reduced.b, reduced.c, reduced.d))))
    pedigree = :(responses(a,b,c,d) ~ 1+shared(x)+animal_dep(1|cluster,pedigree=ped,rho=.55))
    precision = :(value ~ 0+trait+x+animal_dep(0+trait|cluster,Ainv=Q,rho=.55))
    pedigree_fit = gllvm(pedigree, reduced; unit=:unit, kernel_env=(; ped))
    supplied = gllvm(precision, long; unit=:unit, trait=:trait,
                     kernel_env=(; Q), kernel_labels=ordered_ids)
    @test pedigree_fit.converged && supplied.converged
    @test nobs(pedigree_fit) == nobs(supplied) == 4 * length(reduced.unit)
    @test loglikelihood(pedigree_fit) ≈ loglikelihood(supplied) atol=2e-6 rtol=0
    @test only(pedigree_fit.sources).covariance ≈ only(supplied.sources).covariance atol=1e-12 rtol=0
    @test size(only(pedigree_fit.sources).covariance, 1) == length(labels)
    @test count(!iszero, only(pedigree_fit.sources).projection[:, findfirst(==(first(labels)), ordered_ids)]) == 0

    # Pedigree IDs define the order regardless of the order of measurement units.
    @test_throws ArgumentError gllvm(pedigree, reduced; unit=:unit, kernel_env=(; ped), kernel_labels=labels)
    no_provider = :(responses(a,b,c,d) ~ 1+animal_indep(1|cluster))
    invalid_common = :(responses(a,b,c,d) ~ 1+animal_dep(1|cluster,pedigree=ped,common=true))
    @test_throws ArgumentError gllvm(no_provider, reduced; unit=:unit)
    @test_throws ArgumentError gllvm(invalid_common, reduced; unit=:unit, kernel_env=(; ped))
end
