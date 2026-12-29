using GLLVModels, DelimitedFiles, Test

out, single_file, replicated_file = ARGS

function table(file, separator='\t')
    data, names = readdlm(file, separator, Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(names)))}(Tuple(collect.(eachcol(data))))
end

as_missing(v) = v == "NA" ? missing : v
approx_column(x, y; atol=4e-5) = all(isapprox.(x, y; atol, rtol=0, nans=true))

function compare_plot(fit, tag, kind; kwargs...)
    graphic = GLLVModels.plot(fit; type=kind, kwargs...)
    rows = graphic.data
    ref = table(joinpath(out, "$tag.tsv"))
    meta = table(joinpath(out, "$tag-meta.tsv"))
    order = table(joinpath(out, "$tag-order.tsv")).trait
    @test graphic.meta.type == only(unique(meta.type))
    @test graphic.meta.source == only(unique(meta.source))
    @test graphic.meta.level == meta.level
    @test graphic.meta.interval_status == only(unique(meta.interval_status))
    @test graphic.meta.rotation_status == only(unique(meta.rotation_status))
    @test all(reverse(p.labels) == order for p in graphic.panels)
    @test getproperty.(rows, :trait) == ref.trait
    for key in (:index, :component, :component_label, :level, :interval_status, :interval_method)
        hasproperty(ref,key) && @test getproperty.(rows,key) == getproperty(ref,key)
    end
    for key in (:estimate, :variance, :proportion, :communality, :plot_proportion)
        hasproperty(ref,key) && @test approx_column(getproperty.(rows,key), getproperty(ref,key))
    end
    if hasproperty(ref,:has_interval)
        @test getproperty.(rows, :has_interval) == (ref.has_interval .== "TRUE")
        for key in (:lower, :upper)
            left, right = getproperty.(rows, key), as_missing.(getproperty(ref,key))
            @test ismissing.(left) == ismissing.(right)
            @test approx_column(collect(skipmissing(left)),collect(skipmissing(right)); atol=1e-14)
        end
    end
    layer = table(joinpath(out, "$tag-layer1.tsv"))
    svg = repr(MIME"image/svg+xml"(), graphic)
    if kind == :communality
        @test occursin("Response-specific uniqueness",svg)
        @test !occursin("Trait-specific uniqueness",svg)
    end
    n = length(order)
    bottom = 86 + 36n
    offset = max(75, 8maximum(textwidth, String.(order)) + 15)
    gap = offset + 360
    panel_x(x, p) = (x-offset-(p-1)*gap)/330
    yr(y) = (bottom-y)/36 + 0.5
    drawn = sort(rows; by=r->r.panel, alg=Base.Sort.MergeSort)
    @test getproperty.(drawn,:panel) == layer.PANEL
    if kind == :integration
        @test approx_column(getproperty.(rows,:y),layer.y; atol=1e-10)
        @test getproperty.(rows,:shape) == layer.shape
        @test getproperty.(rows,:colour) == layer.colour
        points = collect(eachmatch(r"""class="integration-point" transform="translate\(([^ ]+) ([^ )]+)\)""", svg))
        @test length(points) == length(layer.x)
        @test approx_column([panel_x(parse(Float64,m[1]),1) for m in points],layer.x)
        @test approx_column([yr(parse(Float64,m[2])) for m in points],layer.y; atol=1e-10)
    else
        @test getproperty.(drawn,:y) == layer.y
        @test getproperty.(drawn,:fill) == layer.fill
        @test approx_column(getproperty.(drawn,:xmin), layer.xmin)
        @test approx_column(getproperty.(drawn,:xmax), layer.xmax)
        bars = collect(eachmatch(r"""class="variance-segment" x="([^"]+)" y="([^"]+)" width="([^"]+)""", svg))
        @test length(bars) == length(layer.xmin)
        @test approx_column([panel_x(parse(Float64,m[1]),p) for (m,p) in zip(bars,layer.PANEL)],layer.xmin)
        @test approx_column([parse(Float64,m[3])/330 for m in bars],layer.xmax .- layer.xmin)
        @test approx_column([yr(parse(Float64,m[2])+0.36*36) for m in bars],layer.y; atol=1e-10)
    end
    if haskey(kwargs,:boot)
        bounds = table(joinpath(out, "$tag-layer2.tsv"))
        intervals = filter(r -> r.has_interval && (kind == :integration || r.component == "Shared latent (c^2)"), rows)
        if kind == :communality
            sort!(intervals; by=r->r.panel, alg=Base.Sort.MergeSort)
        end
        @test getproperty.(intervals,:lower) == bounds.xmin
        @test getproperty.(intervals,:upper) == bounds.xmax
        @test approx_column(getproperty.(intervals,kind == :integration ? :interval_y : :y),bounds.y; atol=1e-10)
        whiskers = collect(eachmatch(r"""class="variance-whisker" d="M ([^ ]+) ([^ ]+) v 8 M ([^ ]+) ([^ ]+) H ([^ ]+)""",svg))
        @test length(whiskers) == length(bounds.y)
        @test approx_column([panel_x(parse(Float64,m[3]),p) for (m,p) in zip(whiskers,bounds.PANEL)],bounds.xmin)
        @test approx_column([panel_x(parse(Float64,m[5]),p) for (m,p) in zip(whiskers,bounds.PANEL)],bounds.xmax)
        @test approx_column([yr(parse(Float64,m[4])) for m in whiskers],bounds.y; atol=1e-10)
        if kind == :integration
            marks = collect(eachmatch(r"""class="integration-missing" cx="([^"]+)" cy="([^"]+)""",svg))
            ref_rings = table(joinpath(out, "$tag-layer3.tsv"))
            @test length(marks) == length(ref_rings.x)
            @test approx_column([panel_x(parse(Float64,m[1]),1) for m in marks],ref_rings.x)
            @test approx_column([yr(parse(Float64,m[2])) for m in marks],ref_rings.y; atol=1e-10)
        else
            marks = collect(eachmatch(r"""class="communality-boundary" cx="([^"]+)" cy="([^"]+)" r="4" fill="([^"]+)""",svg))
            ref_centres = table(joinpath(out, "$tag-layer3.tsv"))
            ref_rings = table(joinpath(out, "$tag-layer4.tsv"))
            for (fills, expected) in (("#2B2B2B",ref_centres),("white",ref_rings))
                selected = filter(m -> m[3] == fills, marks)
                @test length(selected) == length(expected.x)
                @test approx_column([panel_x(parse(Float64,m[1]),p) for (m,p) in zip(selected,expected.PANEL)],expected.x)
                @test approx_column([yr(parse(Float64,m[2])) for m in selected],expected.y; atol=1e-10)
            end
        end
    end
    open(io -> show(io, MIME"image/svg+xml"(), graphic), joinpath(out, "$tag-julia.svg"), "w")
    return graphic
end

@testset "Ordinary fitted Gaussian variance views" begin
    single = gllvm(:(responses(c,a,d,b) ~ 1 + latent(1 | unit,d=2,unique=false)),
                   table(single_file); unit=:unit)
    for kind in (:integration,:communality,:variance)
        compare_plot(single, "single-$kind", kind)
    end
    d = table(replicated_file, ',')
    fit = gllvm(:(responses(a,b,c) ~ 1 + latent(1 | unit,d=1,unique=true) +
                  latent(1 | unit_obs,d=1,unique=true)), d; unit=:unit,unit_obs=:unit_obs,
                  known_sigma_eps=0.3)
    for kind in (:integration,:communality,:variance)
        compare_plot(fit, "replicated-$kind", kind; level=:unit)
    end
    raw = extract_proportions(fit; format=:wide)
    @test all(isapprox.(0.09, raw.residual .* raw.total_variance; atol=1e-15))
    @test all(extract_ICC_site(fit) .> raw.shared_unit .+ raw.unique_unit)
    boot = (repeatability=(trait=["c","a"], lower=[.4,.6], upper=[.7,.9]),
            communality_B=(trait=["b","a"], lower=[.85,.3], upper=[1,.8]),
            communality_W=(trait=["b","c"], lower=[.35,.5], upper=[.7,missing]))
    compare_plot(fit, "replicated-integration-boot", :integration; boot)
    compare_plot(fit, "replicated-communality-boot", :communality; boot)
    @test GLLVModels.plot(fit; type=:variance, boot).data == GLLVModels.plot(fit; type=:variance).data
    wide = extract_proportions(single; format=:wide)
    wide_r = table(joinpath(out, "single-proportions-wide.tsv"))
    @test keys(wide) == keys(wide_r)
    @test wide.trait == wide_r.trait
    for key in (:shared_unit, :residual, :total_variance)
        @test approx_column(wide[key], wide_r[key])
    end
    @test wide.shared_unit ≈ extract_proportions(single.fit)
end
