using DelimitedFiles, GLLVModels, LinearAlgebra, SparseArrays, Test

@testset "Quoted phylo_indep with a supplied matrix" begin
    assets = joinpath(@__DIR__, "..", "..", "docs", "src", "assets")
    raw, names = readdlm(joinpath(assets,"phylo-indep-responses.csv"), ',', Any; header=true)
    wide = NamedTuple{Tuple(Symbol.(vec(names)))}(Tuple(collect.(eachcol(raw))))
    wide = merge(wide, (x=Float64.(wide.x),))
    K, header = readdlm(joinpath(assets,"phylo-indep-covariance.csv"), ',', Float64; header=true)
    labels = vec(string.(header))
    C = K + 1e-8I
    cov = :(responses(a,b,c,d) ~ 1 + shared(x) + phylo_indep(1|cluster,vcv=K,rho=.55))
    fit = gllvm(cov,wide;unit=:unit,kernel_env=(;K),kernel_labels=labels)
    @test fit.converged && fit.hessian_positive_definite
    @test nobs(fit) == 256
    @test only(fit.sources).name === :phy
    @test diag(only(fit.sources).covariance) == diag(C)
    @test only(fit.sources).covariance ≈ .55C + .45Diagonal(diag(C)) atol=1e-14 rtol=0
    @test loglikelihood(fit) ≈ -106.359872062489 atol=2e-6 rtol=0

    order = reverse(eachindex(labels))
    Q = sparse(inv(Symmetric(K[order,order])))
    common = :(responses(a,b,c,d) ~ 1 + shared(x) +
                phylo_indep(1|cluster,Ainv=Q,rho=.55,common=true))
    scalar_fit = gllvm(common,wide;unit=:unit,kernel_env=(;Q),kernel_labels=labels[order])
    @test scalar_fit.converged
    @test only(scalar_fit.sources).common
    @test only(scalar_fit.sources).covariance[order,order] ≈ only(fit.sources).covariance
    @test allunique(diag(only(fit.trait_covariances)))
    @test length(unique(diag(only(scalar_fit.trait_covariances)))) == 1

    marker = GLLVModels.phylo_indep(:cluster;common=true)
    @test marker.group === :cluster && marker.common
    aliases = :(responses(a,b,c,d) ~ 1 + phylo_indep(1|cluster,vcv=K,A=K))
    @test_throws ArgumentError gllvm(aliases,wide;unit=:unit,kernel_env=(;K))
    @test_throws ArgumentError gllvm(cov,wide;unit=:unit,kernel_env=(;K),kernel_labels=fill("g",size(K,1)))
    @test_throws DimensionMismatch gllvm(cov,wide;unit=:unit,kernel_env=(;K),kernel_labels=labels[2:end])
    @test_throws ArgumentError gllvm(cov,merge(wide,(cluster=fill(first(labels),length(wide.unit)),));
                                    unit=:unit,kernel_env=(;K),kernel_labels=labels)
    invalid = copy(K)
    invalid[1,2] = invalid[2,1] = 5
    @test_throws ArgumentError gllvm(cov,wide;unit=:unit,kernel_env=(K=invalid,),kernel_labels=labels)
    @test_throws ArgumentError gllvm(common,wide;unit=:unit,kernel_env=(Q=-Q,),kernel_labels=labels[order])
    @test_throws ArgumentError gllvm(cov,wide;unit=:unit,kernel_env=(;K),kernel_labels=[labels[2:end];"absent"])
end
