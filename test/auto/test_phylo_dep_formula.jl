using DelimitedFiles, GLLVModels, LinearAlgebra, SparseArrays, Test

@testset "Quoted phylo_dep with a supplied matrix" begin
    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    raw, names = readdlm(joinpath(assets, "phylo-indep-responses.csv"), ',', Any; header=true)
    columns = NamedTuple{Tuple(Symbol.(vec(names)))}(Tuple(collect.(eachcol(raw))))
    wide = merge(columns, (x=Float64.(columns.x),))
    long = (unit=repeat(wide.unit; inner=4), cluster=repeat(wide.cluster; inner=4),
            trait=repeat(["a", "b", "c", "d"]; outer=length(wide.unit)),
            x=repeat(wide.x; inner=4),
            value=vec(permutedims(hcat(wide.a, wide.b, wide.c, wide.d))))
    V, header = readdlm(joinpath(assets, "phylo-indep-covariance.csv"), ',', Float64; header=true)
    labels = vec(string.(header))
    order = reverse(eachindex(labels))
    Q = sparse(inv(Symmetric(V[order, order])))
    covariance = :(traits(a,b,c,d) ~ 1 + shared(x) + phylo_dep(1 | cluster, vcv=V))
    precision = :(value ~ 0 + trait + x + phylo_dep(0 + trait | cluster, Ainv=Q))
    wide_fit = gllvm(covariance, wide; unit=:unit, kernel_env=(;V), kernel_labels=labels)
    long_fit = gllvm(precision, long; unit=:unit, trait=:trait, kernel_env=(;Q), kernel_labels=labels[order])
    @test wide_fit.converged && long_fit.converged
    @test nobs(wide_fit) == nobs(long_fit) == 256
    @test loglikelihood(wide_fit) ≈ -99.78768357130613 atol=2e-6 rtol=0
    @test loglikelihood(long_fit) ≈ loglikelihood(wide_fit) atol=2e-6 rtol=0
    @test only(wide_fit.sources).name === only(long_fit.sources).name === :phy
    @test only(wide_fit.sources).mode === only(long_fit.sources).mode === :dep
    @test only(long_fit.sources).covariance[order, order] ≈ V + 1e-8I
    fitted = only(wide_fit.trait_covariances)
    @test abs(fitted[2,1]) > 0.05
    @test only(long_fit.trait_covariances) ≈ fitted atol=3e-5 rtol=0

    # Removing a group with a correlated provider still uses the marginal covariance.
    used = labels[2:end]
    shortened = map(column -> column[in.(wide.cluster, Ref(used))], wide)
    omitted = gllvm(covariance, shortened; unit=:unit, kernel_env=(;V), kernel_labels=labels)
    shortened_long = map(column -> column[in.(long.cluster, Ref(used))], long)
    marginalized = gllvm(precision, shortened_long; unit=:unit,
                         kernel_env=(;Q), kernel_labels=labels[order])
    @test omitted.converged && marginalized.converged
    @test loglikelihood(marginalized) ≈ loglikelihood(omitted) atol=2e-6 rtol=0
    @test only(marginalized.sources).covariance[order, order] ≈ V + 1e-8I

    both = :(responses(a,b,c,d) ~ 1 + phylo_dep(1 | cluster, A=V, vcv=V))
    shared = :(responses(a,b,c,d) ~ 1 + phylo_dep(1 | cluster, vcv=V, common=true))
    slope = :(responses(a,b,c,d) ~ 1 + phylo_dep(1 + x | cluster, vcv=V))
    @test_throws ArgumentError gllvm(both, wide; unit=:unit, kernel_env=(;V))
    @test_throws ArgumentError gllvm(shared, wide; unit=:unit, kernel_env=(;V))
    @test_throws ArgumentError gllvm(slope, wide; unit=:unit, kernel_env=(;V))
    @test_throws ArgumentError gllvm(precision, long; unit=:unit, response=:response, trait=:trait,
                                    kernel_env=(;Q), kernel_labels=labels[order])
    @test_throws ArgumentError gllvm(precision, long; unit=:unit, trait=:trait,
                                    kernel_env=(Q=-Q,), kernel_labels=labels[order])
end
