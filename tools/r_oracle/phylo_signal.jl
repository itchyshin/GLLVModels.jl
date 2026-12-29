using DelimitedFiles, GLLVModels, Test

kernel_dir, structured_dir, oracle = ARGS
read_numeric(path) = readdlm(path, ',', Float64; skipstart=1)
function check_signal(fit, key, labels)
    target_loglik = parse(Float64, only(readlines(joinpath(oracle,"$key-likelihood.txt"))))
    @test fit.converged
    @test fit.loglik ≈ target_loglik atol=1e-6 rtol=0
    for link in ("none","auto"), method in ("profile","wald","bootstrap")
        path = joinpath(oracle, "$key-$link.tsv")
        reference, headings = readdlm(path, '\t', Any; header=true)
        table = extract_phylo_signal(fit; rule=:gllvmtmb, response_names=labels,
                                     link_residual=link, method)
        @test collect(keys(table)) == Symbol.(vec(headings))
        @test table.trait == labels == reference[:,1]
        for j in 2:size(reference,2)
            @test table[j] ≈ Float64.(reference[:,j]) atol=3e-5 rtol=0
        end
    end
    @test_throws r"ci = true is not implemented" extract_phylo_signal(
        fit; rule=:gllvmtmb, ci=true, link_residual="auto")
    @test_throws ArgumentError extract_phylo_signal(fit; rule=:gllvmtmb, method="unknown")
    @test_throws ArgumentError extract_phylo_signal(fit; rule=:gllvmtmb, link_residual="unknown")
end

@testset "Pinned Gaussian phylogenetic signal points" begin
    Y = read_numeric(joinpath(structured_dir,"phy-y.csv"))
    provider = read_numeric(joinpath(structured_dir,"phy-K.csv"))
    units = ["u" * lpad(string(i),2,'0') for i in axes(Y,2)]
    phy = fit_phylo_latent_gllvm(Y,units; vcv=provider,tip_labels=units,g_tol=1e-7)
    check_signal(phy,"bare",["c","a","b"])
    @test extract_phylo_signal(phy).trait == ["trait1","trait2","trait3"]
    @test extract_phylo_signal(phy).H2 == ones(3)
    @test_throws r"GJL-GATE-PHYLO-LATENT-SIGNAL-CI" extract_phylo_signal(phy;ci=true)

    raw, header = readdlm(joinpath(kernel_dir,"wide.csv"), ',', Any; header=true)
    wide = NamedTuple{Tuple(Symbol.(vec(header)))}((
        Int.(raw[:,1]), String.(raw[:,2]), (Float64.(raw[:,j]) for j in 3:size(raw,2))...,
    ))
    K, header = readdlm(joinpath(kernel_dir,"kernel.csv"), ',', Float64; header=true)
    kernel_labels = String.(vec(header))
    fit = gllvm(:(responses(a,b,c,d) ~ 1+shared(x)+kernel_latent(cluster,K,d=2,name="cross")),
                wide; unit=:unit, kernel_env=(; K), kernel_labels, g_tol=1e-8,iterations=2000)
    check_signal(fit,"kernel",["a","b","c","d"])
end
