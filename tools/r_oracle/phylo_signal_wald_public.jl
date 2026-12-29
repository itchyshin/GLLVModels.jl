using GLLVModels, DelimitedFiles, LinearAlgebra, Test

path = only(ARGS)
tabulate(file) = readdlm(joinpath(path, file), '\t', Any; header=true)[1]
rows = readdlm(joinpath(path, "data.tsv"), '\t', Any)
wide = readdlm(joinpath(path, "wide.tsv"), '\t', Any)
K = readdlm(joinpath(path, "kernel.tsv"), '\t', Float64)
data = (response=String.(rows[:,1]), cluster=String.(rows[:,2]),
        unit=String.(rows[:,4]), value=Float64.(rows[:,5]))
wide_data = (cluster=String.(wide[:,1]), unit=String.(wide[:,2]),
             second=Float64.(wide[:,3]), first=Float64.(wide[:,4]))
expected_ll = parse(Float64, readchomp(joinpath(path, "loglik.txt")))
kernel_labels = sort(unique(data.cluster))
formula = :(value ~ 0 + response + phylo_indep(0 + response | cluster, vcv=K) +
                  indep(0 + response | cluster))
wide_formula = :(responses(second, first) ~ 1 + indep(1 | cluster) +
                         phylo_indep(1 | cluster, vcv=K))
fit = gllvm(formula, data; response=:response, unit=:unit, cluster=:cluster,
            kernel_env=(; K), kernel_labels, g_tol=1e-6)
wide_fit = gllvm(wide_formula, wide_data; unit=:unit, kernel_env=(; K), kernel_labels, g_tol=1e-6)

function check_rows(report, labels, expected; reorder=false)
    expected_rows = reorder ? indexin(labels, expected[:,1]) : eachindex(labels)
    @test length(report) == length(labels)
    @test getproperty.(report, :trait) == labels
    for (row, position) in zip(report, expected_rows)
        @test row.trait == expected[position,1]
        @test row.method == expected[position,5] == "wald(numeric)"
        @test row.H2 ≈ expected[position,2] atol=3e-6
        @test row.lower ≈ expected[position,3] atol=2e-5
        @test row.upper ≈ expected[position,4] atol=2e-5
    end
end

@testset "Paired Gaussian phylogenetic signal Wald report" begin
    for f in (fit,wide_fit)
        @test f isa GaussianSourcesFit
        @test f.converged && f.hessian_positive_definite
        @test f.loglik ≈ expected_ll atol=1e-8
        @test nobs(f) == length(data.value)
        @test getfield.(f.sources,:name) == [:phy,:cluster]
    end
    observed = profile_ci_phylo_signal(fit; trait_idx=[1,2,1], level=.90)
    check_rows(observed, ["first","second","first"], tabulate("interval.tsv"))
    check_rows(profile_ci_phylo_signal(fit), ["first","second"], tabulate("default.tsv"); reorder=true)
    check_rows(profile_ci_phylo_signal(wide_fit; level=.90), ["second","first"], tabulate("wide-bounds.tsv"); reorder=true)
    @test profile_ci_phylo_signal(fit; trait_idx=1, level=.90) == observed[1:1]
    @test profile_ci_phylo_signal(fit; trait_idx=Int[]) === nothing
    for selector in (true, 0, 3, 1.5, [1,0])
        @test_throws ArgumentError profile_ci_phylo_signal(fit; trait_idx=selector)
    end
    @test_throws ArgumentError profile_ci_phylo_signal(fit; level=1)
    @test_throws ArgumentError profile_ci_phylo_signal(fit; phylo_level=:missing)
    @test_throws ArgumentError gllvm(formula, data; response=:response, unit=:unit,
        cluster=:unit, kernel_env=(; K))
    wrong = :(value ~ 0 + response + phylo_indep(0 + response | cluster, vcv=K) + indep(0 + response | unit))
    @test_throws ArgumentError gllvm(wrong, data; response=:response, unit=:unit, kernel_env=(; K))

    point = extract_phylo_signal(fit; phylo_level=:phy, cluster_level=:cluster,
                                  response_names=["first","second"])
    @test getproperty.(observed, :H2) ≈ point.H2[[1,2,1]] atol=1e-14
    expected_report = tabulate("extractor.tsv")
    aligned = indexin(["first","second"], expected_report[:,1])
    for method in (:profile, "wald")
        report = extract_phylo_signal(fit; phylo_level=:phy, cluster_level=:cluster,
                                      ci=true, method, conf_level=.9)
        @test keys(report) == (:trait,:H2,:C2_non,:Psi,:V_eta,:H2_lower,:H2_upper,:H2_method)
        @test report.trait == expected_report[aligned,1]
        @test report.H2 ≈ Float64.(expected_report[aligned,2]) atol=3e-6
        @test report.H2_lower ≈ Float64.(expected_report[aligned,6]) atol=2e-5
        @test report.H2_upper ≈ Float64.(expected_report[aligned,7]) atol=2e-5
        @test report.H2_method == expected_report[aligned,8]
    end
    @test_throws ArgumentError extract_phylo_signal(fit; phylo_level=:phy, cluster_level=:cluster,
                                                   ci=true, link_residual=:auto)
    @test_throws ArgumentError extract_phylo_signal(fit; phylo_level=:phy, cluster_level=:cluster,
                                                   ci=true, method=:bootstrap)
    V = diag(fit.trait_covariances[1]) + diag(fit.trait_covariances[2])
    @test point.V_eta ≈ V
    @test point.H2 + point.Psi ≈ ones(2)
end
