using GLLVModels, DelimitedFiles, LinearAlgebra, Test

const ForwardDiff = GLLVModels.ForwardDiff

dir = only(ARGS)
read_case(file) = readdlm(joinpath(dir, file * ".tsv"), '\t', Any)
raw = read_case("data")
K = Float64.(read_case("kernel"))
data = (; unit=String.(raw[:,1]), response=String.(raw[:,2]),
          cluster=String.(raw[:,3]), value=Float64.(raw[:,4]))
fit = gllvm(:(value ~ 0 + response + phylo_latent(cluster,d=1,vcv=K,unique=true) +
              indep(0 + response | cluster)), data; response=:response, unit=:unit,
            kernel_env=(;K), g_tol=1e-6)
expected = read_case("curve")
refit = profile_phylo_signal(fit; trait_idx=3, n_grid=5, conf_level=.8)
println((fit.loglik, refit.estimate, refit.objective, refit.refit_bounds))
println("R interpolated deviance differences ", refit.delta_deviance - Float64.(expected[:,4]))
println("Exact R objective differences ", refit.objective - vec(Float64.(read_case("exact"))))
@testset "Pinned phylogenetic diagonal signal profile" begin
    @test fit.converged
    @test fit.hessian_positive_definite
    dense = GLLVModels._phylo_signal_likelihood(fit)
    blocks = GLLVModels._phylo_diagonal_profile_likelihood(fit, 1, 2)
    moved = fit.parameters + range(-.07,.03; length=length(fit.parameters))
    for par in (fit.parameters, moved)
        @test blocks(par) ≈ dense(par) atol=1e-9 rtol=0
        @test maximum(abs, ForwardDiff.gradient(blocks,par) - ForwardDiff.gradient(dense,par)) < 1e-7
    end

    @test nobs(fit) == length(data.value)
    @test loglikelihood(fit) ≈ only(read_case("polished-loglik")) atol=1e-6 rtol=0
    @test loglikelihood(fit) >= only(read_case("loglik")) - 1e-6
    @test refit.quantity === :phylogenetic_diagonal_share
    @test refit.target == expected[:,1]
    @test refit.profile_value ≈ Float64.(expected[:,2]) atol=2e-5 rtol=0
    @test refit.estimate ≈ Float64.(expected[:,5]) atol=2e-5 rtol=0
    @test refit.conf_level == Float64.(expected[:,6])
    @test refit.objective ≈ vec(Float64.(read_case("exact"))) atol=2e-4 rtol=0
    @test refit.delta_deviance ≈ 2 .* (refit.objective .+ fit.loglik) atol=1e-12 rtol=0
    @test only(refit.refit_bounds).target == "phylo_signal:third"
    @test only(refit.refit_bounds).upper ≈ only(Float64.(read_case("bounds")[:,3])) atol=0.005 rtol=0
    @test only(refit.refit_bounds).lower == 0
    @test maximum(abs, refit.delta_deviance - Float64.(expected[:,4])) < 0.025
    total = extract_phylo_signal(fit; phylo_level=:phy, cluster_level=:cluster)
    @test total.H2[3] ≈ read_case("shares")[3,1] atol=2e-5 rtol=0
    @test total.H2[3] - first(refit.estimate) > .2
    @test_throws ArgumentError profile_phylo_signal(fit; trait_idx=[1,4])
    @test_throws ArgumentError profile_phylo_signal(fit; conf_level=1)
    @test_throws ArgumentError profile_phylo_signal(fit; n_grid=0)
end

@testset "Fitted phylogenetic profile figures" begin
    figure = GLLVModels.plot(refit)
    svg = repr(MIME"image/svg+xml"(), figure)
    guide(text, kind) = [parse(Float64, m.captures[1]) for m in
        eachmatch(Regex("class=\"$kind\" data-value=\"([^\"]+)\""), text)]
    panel, = figure.panels
    pinned_guides = vec(Float64.(read_case("plot-guides")))
    @test only(guide(svg, "cutoff")) ≈ pinned_guides[1]
    @test only(guide(svg, "estimate")) ≈ pinned_guides[2] atol=2e-5 rtol=0
    @test only(guide(svg, "profile-lower")) == pinned_guides[3] == 0
    upper = only(guide(svg, "profile-upper"))
    @test upper ≈ pinned_guides[4] atol=0.005 rtol=0
    @test upper > maximum(refit.profile_value)
    @test upper == only(refit.refit_bounds).upper
    @test only(panel.bounds.estimate_natural) == first(refit.estimate)
    @test occursin("Phylogenetic diagonal share</text>", svg)
    @test count("class=\"sampled-point\"", svg) == length(refit.profile_value)
    points = Float64.(read_case("plot-points"))
    @test panel.curve.parm_value_natural ≈ points[:,1] atol=2e-5 rtol=0
    @test maximum(abs, panel.curve.deviance_drop .- points[:,2]) < .025
    # Compare the emitted SVG coordinates with the plotted data, not just the figure fields.
    xs = [parse(Float64, m.captures[1]) for m in
          eachmatch(r"""class="sampled-point" cx="([^"]+)" """, svg)]
    ys = [parse(Float64, m.captures[1]) for m in
          eachmatch(r"""class="sampled-point" cx="[^"]+" cy="([^"]+)" """, svg)]
    cutoff = only(guide(svg, "cutoff"))
    @test xs ≈ 70 .+ 490 .* (refit.profile_value .+ 0.04 * upper) ./ (1.08 * upper)
    @test occursin(r"""class="profile-upper" [^>]*stroke-dasharray="7 4"/>""", svg)
    @test ys ≈ 295 .- 207 .* refit.delta_deviance ./ (1.08 * cutoff)
    @test occursin("class=\"profile-curve\"", svg)
    for interval in (false, 1)
        no_interval = repr(MIME"image/svg+xml"(), GLLVModels.plot(refit; interval))
        @test isempty(guide(no_interval, "profile-lower"))
        @test isempty(guide(no_interval, "profile-upper"))
        @test guide(no_interval, "cutoff") == guide(svg, "cutoff")
        @test guide(no_interval, "estimate") == guide(svg, "estimate")
    end

    other_target = "phylo_signal:second"
    pair = merge(refit, (;
        target=vcat(refit.target, fill(other_target, length(refit.target))),
        profile_value=vcat(refit.profile_value, 0.3 .+ refit.profile_value ./ 2),
        objective=vcat(refit.objective, refit.objective),
        delta_deviance=vcat(refit.delta_deviance, refit.delta_deviance),
        estimate=vcat(refit.estimate, fill(0.5, length(refit.target))),
        conf_level=vcat(refit.conf_level, refit.conf_level),
        refit_bounds=vcat(refit.refit_bounds, [(target=other_target, lower=0.24, upper=missing)]),
    ))
    combined = GLLVModels.plot(pair)
    paired = repr(MIME"image/svg+xml"(), combined)
    lower_rows = read_case("panel-lower")
    upper_row = read_case("panel-upper")
    ordered_panels = [first(p.curve.parm) for p in combined.panels]
    # ggplot's layer rows can have a different order from its displayed facets.
    expected_lower = Dict(String(row[1]) => Float64(row[2]) for row in eachrow(lower_rows))
    @test ordered_panels == sort!(collect(keys(expected_lower)))
    @test String(upper_row[1,1]) == last(ordered_panels)
    @test guide(paired, "profile-lower") == [expected_lower[target] for target in ordered_panels]
    @test guide(paired, "profile-upper") ≈ Float64.(upper_row[:,2]) atol=.005 rtol=0
    @test guide(paired, "cutoff") ≈ fill(pinned_guides[1], 2)
    @test combined.panels[1].curve.parm_value_natural != combined.panels[2].curve.parm_value_natural
    @test occursin("viewBox=\"0 0 1200 360\"", paired)

    reversed = reverse(eachindex(refit.target))
    masked = merge(refit, (;
        target=refit.target[reversed], profile_value=refit.profile_value[reversed],
        estimate=refit.estimate[reversed], conf_level=refit.conf_level[reversed],
        delta_deviance=Union{Missing,Float64}[refit.delta_deviance[reversed[1:2]]; missing;
                                              refit.delta_deviance[reversed[4:5]]],
    ))
    masked_svg = repr(MIME"image/svg+xml"(), GLLVModels.plot(masked))
    @test count("class=\"profile-curve\"", masked_svg) == 2
    @test count("class=\"sampled-point\"", masked_svg) == 4
    @test guide(masked_svg, "profile-upper") == guide(svg, "profile-upper")
    @test_throws ArgumentError GLLVModels.plot(merge(refit, (; target=String[])))
    @test_throws ArgumentError GLLVModels.plot(merge(refit, (; quantity=:total_share)))

    if haskey(ENV, "GLLVM_PROFILE_PLOT_DIR")
        write(joinpath(ENV["GLLVM_PROFILE_PLOT_DIR"], "derived-profile-julia.svg"), svg)
        write(joinpath(ENV["GLLVM_PROFILE_PLOT_DIR"], "derived-profile-panels-julia.svg"), paired)
    end
end
