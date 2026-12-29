using GLLVModels, DelimitedFiles, LinearAlgebra, Test

out = only(ARGS)
read_table(name) = first(readdlm(joinpath(out,name),'\t',Any;header=true))
data = read_table("crossed-data.tsv")
K = Float64.(read_table("crossed-K.tsv"))
units = String.(data[1:3:end,3])
clusters = String.(data[1:3:end,2])
unit_ids = Int.(indexin(units,unique(units)))
cluster_ids = Int.(indexin(clusters,unique(clusters)))
source_phy = SourceCovariance(K; groups=cluster_ids, name=:phy, mode=:latent, rank=1)
# Relabel the ordinary cluster nodes to verify partition equivalence rather than raw index identity.
nodes = size(K,1)
source_cluster = SourceCovariance(Matrix{Float64}(I,nodes,nodes);
                                  groups=nodes .+ 1 .- cluster_ids, name=:cluster, mode=:indep)
n = length(unique(units))
source_unit = SourceCovariance(Matrix{Float64}(I,n,n);
                               groups=unit_ids, name=:unit, mode=:latent, rank=1)
long = (value=Float64.(data[:,4]),response=String.(data[:,1]),
        unit=repeat(1:length(units),inner=3))
fit = gllvm(@formula(value ~ 1),long; response=:response,unit=:unit,
            sources=[source_phy,source_cluster,source_unit],g_tol=1e-6,iterations=700)
labels = sort(unique(long.response))
selectors = (phylo_level=:phy, cluster_level=:cluster, response_names=labels)

@testset "Pinned crossed Gaussian phylogenetic signal" begin
    @test fit.converged
    ll = parse(Float64,only(readlines(joinpath(out,"crossed-loglik.txt"))))
    @test fit.loglik ≈ ll atol=1e-6 rtol=0
    @test maximum(diag(fit.trait_covariances[3])) > 0.02
    for link in ("none","auto")
        raw, header = readdlm(joinpath(out,"crossed-$link.tsv"),'\t',Any;header=true)
        reference = raw[sortperm(String.(raw[:,1])),:]
        table = extract_phylo_signal(fit; rule=:gllvmtmb, selectors..., link_residual=link)
        @test collect(keys(table)) == Symbol.(vec(header))
        @test table.trait == labels == reference[:,1]
        for j in 2:size(reference,2)
            @test table[j] ≈ Float64.(reference[:,j]) atol=3e-5 rtol=0
        end
        @test table.H2 .+ table.Psi ≈ ones(length(labels)) atol=1e-12
        @test table.V_eta ≈ diag(fit.trait_covariances[1]+fit.trait_covariances[2]) atol=1e-12
        @test maximum(abs, table.V_eta-diag(sum(fit.trait_covariances))) > 0.02
    end
    @test_throws ArgumentError extract_phylo_signal(fit;rule=:gllvmtmb)
    @test_throws ArgumentError extract_phylo_signal(fit;rule=:gllvmtmb,phylo_level=:phy)
    @test_throws r"same fitted grouping" extract_phylo_signal(fit;rule=:gllvmtmb,
                                                             phylo_level="phy",cluster_level="unit")
    @test_throws r"separate sources" extract_phylo_signal(fit;rule=:gllvmtmb,
                                                         phylo_level=:cluster,cluster_level=:cluster)
    @test_throws ArgumentError extract_phylo_signal(fit;rule=:gllvmtmb,phylo_level=:missing,cluster_level=:cluster)

    # These copies deliberately alter source metadata to exercise report admission before
    # any fitted covariance can be interpreted under the wrong grouping.
    proportional = deepcopy(fit)
    proportional.sources[1].covariance .= Matrix{Float64}(I,nodes,nodes)
    @test_throws r"proportional" extract_phylo_signal(proportional;selectors...)
    weighted = deepcopy(fit)
    weighted.sources[1].projection .*= 0.5
    @test_throws r"single grouping level" extract_phylo_signal(weighted;selectors...)
    overlapping = deepcopy(fit)
    overlapping.sources[3] = SourceCovariance(K; groups=cluster_ids, name=:unit, mode=:latent, rank=1)
    @test_throws r"also uses the phylogenetic grouping" extract_phylo_signal(overlapping;selectors...)
end
