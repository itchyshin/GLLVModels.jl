using GLLVModels, DelimitedFiles, LinearAlgebra, Statistics, Test

out, single_file, replicated_file = ARGS

function table(file, separator='\t')
    data, names = readdlm(file,separator,Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(names)))}(Tuple(collect.(eachcol(data))))
end

function checked_meta(figure,tag)
    ref = table(joinpath(out,"$tag-meta.tsv"))
    @test figure.meta.type == only(unique(ref.type))
    @test figure.meta.source == only(unique(ref.source))
    @test figure.meta.level == ref.level
    @test figure.meta.rotation_status == only(unique(ref.rotation_status))
    return repr(MIME"image/svg+xml"(),figure)
end

function check_loadings(fit,tag; kwargs...)
    figure = GLLVModels.plot(fit; type=:loadings,kwargs...)
    svg = checked_meta(figure,tag)
    data = figure.data
    ref = table(joinpath(out,"$tag.tsv"))
    shape = table(joinpath(out,"$tag-tiles.tsv"))
    @test [r.trait for r in data] == ref.trait
    @test [r.factor for r in data] == ref.factor
    @test [r.level for r in data] == ref.level
    @test [r.pinned for r in data] == (ref.pinned .== "TRUE")
    @test [r.x for r in data] == shape.x
    @test [r.y for r in data] == shape.y
    @test [r.panel for r in data] == shape.PANEL
    for ids in values(Dict(group => findall(i -> (ref.level[i],ref.factor[i]) == group,eachindex(data))
                           for group in zip(ref.level,ref.factor)))
        x = [data[i].loading for i in ids]
        y = Float64.(ref.loading[ids])
        s = dot(x,y) < 0 ? -1 : 1
        @test maximum(abs,s*x-y) < 1e-5
    end
    @test count("class=\"loading-tile\"",svg) == length(data)
    @test count("class=\"fixed-loading-marker\"",svg) == count(r -> r.pinned,data)
    @test count("class=\"loading-value\"",svg) == (length(data) <= 60 ? length(data) : 0)
    open(io -> show(io,MIME"image/svg+xml"(),figure),joinpath(out,"$tag-julia.svg"),"w")
end

function check_ordination(fit,tag; kwargs...)
    figure = GLLVModels.plot(fit;type=:ordination,kwargs...)
    svg = checked_meta(figure,tag)
    scores,loads = figure.data.scores,figure.data.loadings
    rs = table(joinpath(out,"$tag-scores.tsv"))
    rl = table(joinpath(out,"$tag-loadings.tsv"))
    rp = table(joinpath(out,"$tag-points.tsv"))
    ra = table(joinpath(out,"$tag-arrows.tsv"))
    @test length(scores) == length(rs.x) == length(rp.x)
    @test [r.trait for r in loads] == rl.trait
    @test count("class=\"ordination-score\"",svg) == length(scores)
    @test count("class=\"ordination-loading\"",svg) == length(loads) == length(ra.x)
    @test count("class=\"ordination-panel\"",svg) == length(figure.meta.panels)
    p = length(unique(rl.trait))
    n = length(scores) ÷ length(figure.meta.panels)
    one_axis = isempty(last(first(figure.meta.panels)))
    limit = max(1.0, maximum(max(abs(r.x),abs(r.y)) for r in scores),
                maximum(one_axis ? abs(r.x) : max(abs(r.label_x),abs(r.label_y)) for r in loads))
    rendered_panels = collect(eachmatch(r"<g class=\"ordination-panel\" data-panel=\"\d+\">(.*?)</g>"s,svg))
    for (index,pair) in pairs(figure.meta.panels)
        l = (index-1)*p .+ (1:p)
        r = (index-1)*n .+ (1:n)
        ids = string.(rs.row_id[r])
        ord = [only(findall(==(s.row_id),ids)) for s in scores[r]]
        expected_x = Float64.(rs.x[r][ord])
        expected_y = Float64.(rs.y[r][ord])
        x = [s.x for s in scores[r]]
        y = [s.y for s in scores[r]]
        sx = dot(x,expected_x) < 0 ? -1 : 1
        sy = dot(y,expected_y) < 0 ? -1 : 1
        @test maximum(abs,sx*x-expected_x) < 4e-5
        @test maximum(abs,sy*y-expected_y) < 4e-5
        @test expected_x == Float64.(rp.x[r][ord]) && expected_y == Float64.(rp.y[r][ord])
        drawn_x = [v.x for v in loads[l]]
        drawn_y = [v.y for v in loads[l]]
        if one_axis
            @test maximum(abs,sx*drawn_x-Float64.(rl.loading[l])) < 4e-5
            @test sx*drawn_y == ra.yend[l]
        else
            @test maximum(abs,sx*drawn_x-Float64.(rl.x[l])) < 4e-5
            @test maximum(abs,sy*drawn_y-Float64.(rl.y[l])) < 4e-5
            @test maximum(abs,sx*[v.loading_x for v in loads[l]]-Float64.(rl.loading_x[l])) < 4e-5
            @test maximum(abs,sy*[v.loading_y for v in loads[l]]-Float64.(rl.loading_y[l])) < 4e-5
            if sx == sy == 1
                @test maximum(abs,[v.label_x for v in loads[l]]-Float64.(rl.label_x[l])) < 4e-5
                @test maximum(abs,[v.label_y for v in loads[l]]-Float64.(rl.label_y[l])) < 4e-5
            end
        end
        @test maximum(abs,sx*drawn_x-Float64.(ra.xend[l])) < 4e-5
        @test maximum(abs,(one_axis ? sx : sy)*drawn_y-Float64.(ra.yend[l])) < 4e-5
        panel = rendered_panels[index][1]
        frame = match(r"<rect x=\"([^\"]+)\" y=\"([^\"]+)\" width=\"([^\"]+)\"",panel)
        left, top, side = parse.(Float64,frame.captures)
        px_to_x(x) = (x-left-side/2)/(0.42side/limit)
        px_to_y(y) = (top+side/2-y)/(one_axis ? 0.6side : 0.42side/limit)
        dots = collect(eachmatch(r"class=\"ordination-score\" cx=\"([^\"]+)\" cy=\"([^\"]+)\"",panel))
        arrows = collect(eachmatch(r"class=\"ordination-loading\" x1=\"[^\"]+\" y1=\"[^\"]+\" x2=\"([^\"]+)\" y2=\"([^\"]+)\"",panel))
        @test maximum(abs, sx .* [px_to_x(parse(Float64,m[1])) for m in dots] .- expected_x) < 4e-5
        @test maximum(abs, sy .* [px_to_y(parse(Float64,m[2])) for m in dots] .- expected_y) < 4e-5
        @test maximum(abs, sx .* [px_to_x(parse(Float64,m[1])) for m in arrows] .- Float64.(ra.xend[l])) < 4e-5
        @test maximum(abs, (one_axis ? sx : sy) .* [px_to_y(parse(Float64,m[2])) for m in arrows] .- Float64.(ra.yend[l])) < 4e-5
        if length(figure.meta.panels) > 1
            @test all(==(pair[1]),rs.axis_x[r]) && all(==(pair[2]),rs.axis_y[r])
        end
    end
    open(io -> show(io,MIME"image/svg+xml"(),figure),joinpath(out,"$tag-julia.svg"),"w")
end

@testset "Ordinary Gaussian loading and ordination plots" begin
    single = table(single_file)
    wide = gllvm(:(responses(c,a,d,b) ~ 1 + latent(1 | unit,d=2,unique=false)),
                 single; unit=:unit)
    check_loadings(wide,"wide-loadings")
    check_ordination(wide,"wide-ordination")
    check_ordination(wide,"wide-raw-swapped"; axes=(2,1),rotation=:none,standardize_loadings=true)
    check_ordination(wide,"wide-unordered"; order_axes=false,sign_anchor=:none)
    check_ordination(wide,"wide-anchors"; anchor_traits=["b","d"])
    @test_throws ArgumentError GLLVModels.plot(wide; type=:ordination,level=(:unit,:unit_obs))
    @test_throws ArgumentError GLLVModels.plot(wide; type=:ordination,axes=(2,2))

    data = table(replicated_file,',')
    sd = max(1e-3 * std(vec(Float64.(hcat(data.a,data.b,data.c)))),1e-6)
    fit = gllvm(:(responses(a,b,c) ~ 1 + latent(1 | unit,d=1,unique=true) +
                  latent(1 | unit_obs,d=1,unique=true)),
                data; unit=:unit,unit_obs=:unit_obs,known_sigma_eps=sd)
    check_loadings(fit,"replicated-loadings")
    check_loadings(fit,"record-loadings"; level=:unit_obs)
    check_ordination(fit,"replicated-ordination")
    check_ordination(fit,"record-ordination"; level=:unit_obs,standardize_loadings=true)

    three = gllvm(:(responses(a,b,c,d,e,f) ~ 1 + latent(1 | unit,d=3,unique=false)),
                  table(joinpath(out,"rank-three-data.tsv")); unit=:unit)
    check_ordination(three,"rank-three-default")
    check_ordination(three,"rank-three-explicit"; axes=(3,1,2))

    t = collect(-4.0:4.0)
    fixed = (; unit=1:9,a=t,b=.8*t .+ cos.(t),c=-.4*t .+ sin.(t))
    pins = reshape(Union{Missing,Float64}[.65,missing,missing],3,1)
    constrained = gllvm(:(responses(a,b,c) ~ 0 + latent(1 | unit,d=1,unique=false)),
                        fixed; lambda_constraint=(unit=pins,))
    check_loadings(constrained,"fixed-loadings")
end
