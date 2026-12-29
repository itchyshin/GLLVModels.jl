using DelimitedFiles, GLLVModels, LinearAlgebra, Test

function read_reference(directory, name)
    path(suffix) = joinpath(directory, "$name-$suffix.tsv")
    stats, stat_names = readdlm(path("stats"), '\t', Float64; header=true)
    statistics = NamedTuple{Tuple(Symbol.(vec(stat_names)))}(Tuple(vec(stats)))
    beta, _ = readdlm(path("beta"), '\t', Float64; header=true)
    kernel, names = readdlm(path("kernel"), '\t', Any; header=true)
    labels = String.(kernel[:, 1])
    @test labels == String.(vec(names)[2:end])
    return (; statistics..., beta=vec(beta), labels, kernel=Float64.(kernel[:, 2:end]))
end

raw, names = readdlm(ARGS[1], ',', Any; header=true)
wide = NamedTuple{Tuple(Symbol.(vec(names)))}(Tuple(collect.(eachcol(raw))))
wide = merge(wide, (x=Float64.(wide.x), cluster=string.(wide.cluster)))
response_names = ["a", "b", "c", "d"]
long = (unit=repeat(wide.unit; inner=4), cluster=repeat(wide.cluster; inner=4),
        x=repeat(wide.x; inner=4), response=repeat(response_names; outer=length(wide.unit)),
        value=vec(permutedims(hcat(wide.a, wide.b, wide.c, wide.d))))
input_kernel, kernel_names = readdlm(ARGS[2], ',', Float64; header=true)
V = reverse(input_kernel; dims=(1, 2))
labels = reverse(vec(String.(kernel_names)))
Vtop = .35V + .65I

@testset "Pinned legacy gr and ordinary Julia phylo_indep" begin
    @test length(wide.unit) == 64
    @test length(long.value) == 256
    @test length(labels) == 16
    for (placement, provider) in (("term", V), ("global", Vtop))
        ref = read_reference(ARGS[3], placement)
        ref_order = [findfirst(==(label), labels)::Int for label in ref.labels]
        for (layout, formula, table) in (
            (:long, :(value ~ 0 + response + x + phylo_indep(0+response|cluster, common=true, vcv=provider)), long),
            (:wide, :(responses(a,b,c,d) ~ 1 + shared(x) + phylo_indep(1|cluster, common=true, vcv=provider)), wide))
            fit = gllvm(formula, table; unit=:unit, kernel_env=(;provider), kernel_labels=labels, g_tol=1e-8)
            source = only(fit.sources)
            covariance = only(fit.trait_covariances)
            fitted_kernel = source.covariance[ref_order, ref_order]
            report = extract_Omega(fit; tiers=["phy"], response_names, link_residual=:none)
            @test fit.converged
            @test nobs(fit) == ref.nobs == 256
            @test source.common
            @test maximum(abs, fitted_kernel-ref.kernel) < 5e-13
            @test abs(loglikelihood(fit)-ref.ll) < 2e-6
            @test abs(fit.sigma_eps-ref.sigma) < 3e-6
            @test maximum(abs, coef(fit)-ref.beta) < 2e-5
            @test covariance ≈ ref.lam_phy*I atol=3e-5
            @test report.Omega.rownames == response_names
            @test Matrix(report.Omega) ≈ covariance atol=1e-14
            println((placement, layout, nobs=nobs(fit), ll_gap=abs(loglikelihood(fit)-ref.ll),
                coefficient_gap=maximum(abs,coef(fit)-ref.beta),
                group_kernel_gap=maximum(abs,fitted_kernel-ref.kernel),
                variance_gap=maximum(abs,covariance-ref.lam_phy*I)))
        end
    end
end
