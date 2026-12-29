using DelimitedFiles, GLLVModels, Statistics, Test
using Distributions: Normal

const GM = GLLVModels
const QQ_DIR = abspath(first(ARGS))
const RUNTIME = dirname(QQ_DIR)
const POINT_ATOL = 2e-13
const SVG_ATOL = 0.006  # Renderer rounds positions to 0.01 px.

function qq_csv(path)
    data, header = readdlm(path, ',', Any; header = true)
    return NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(data))))
end

function qq_groups(records)
    lookup = Dict{Tuple{String,Int},Vector{Int}}()
    for i in eachindex(records.case, records.panel)
        push!(get!(Vector{Int}, lookup, (string(records.case[i]), Int(records.panel[i]))), i)
    end
    return lookup
end

function qq_oracle(prefix = "")
    ref(name) = qq_csv(joinpath(QQ_DIR, "pin", prefix * name * ".csv"))
    points, lines, panels = ref("points"), ref("lines"), ref("panels")
    return (; points, lines, panels, point_groups = qq_groups(points),
            line_groups = qq_groups(lines))
end

function qq_report(path)
    expected = qq_csv(path)
    columns = keys(expected)[1:17]
    raw = NamedTuple{columns}(getfield.(Ref(expected), columns))
    residual = [v == "NA" ? missing : Float64(v) for v in raw.residual]
    return GM._DiagnosticResidualReport(merge(raw, (; residual)), nothing)
end

function check_panels(plot, case, oracle)
    rows = diagnostic_table(plot)
    panels = oracle.panels
    selected = findall(==(case), panels.case)
    @test length(plot.panels) == length(selected)
    for (i, j) in enumerate(selected)
        @test panels.panel[j] == i
        name, family = string(panels.trait[j]), string(panels.family[j])
        panel = plot.panels[i]
        @test panel.label == "$name · $family"

        points = oracle.points
        key = (case, i)
        p = oracle.point_groups[key]
        @test collect(1:length(p)) == points.rank[p]
        @test length(panel.sample) == panels.plotted_rows[j] == length(p)
        @test panel.sample ≈ Float64.(points.sample[p]) atol=POINT_ATOL rtol=0
        @test panel.theoretical ≈ Float64.(points.theoretical[p]) atol=POINT_ATOL rtol=0

        members = (rows.trait .== name) .& (rows.family .== family)
        @test count(members) == panels.model_rows[j]
        @test count(ismissing, rows.residual[members]) == panels.missing_rows[j]
        @test count(!=("ok"), rows.status[members]) == panels.non_ok_rows[j]

        lines = oracle.lines
        r = oracle.line_groups[key]
        x = Float64.(lines.theoretical[r])
        y = Float64.(lines.sample[r])
        @test x ≈ collect(extrema(panel.theoretical)) atol=POINT_ATOL rtol=0
        xlo, xhi = Statistics.quantile.(Ref(Normal()), (0.25, 0.75))
        ylo, yhi = Statistics.quantile(panel.sample, [0.25, 0.75])
        slope = (yhi - ylo) / (xhi - xlo)
        intercept = ylo - slope * xlo
        @test slope ≈ Float64(lines.slope[first(r)]) atol=POINT_ATOL rtol=0
        @test intercept ≈ Float64(lines.intercept[first(r)]) atol=POINT_ATOL rtol=0
        @test y ≈ intercept .+ slope .* x atol=POINT_ATOL rtol=0
    end
end

function check_svg(plot, case, oracle)
    svg = sprint(show, MIME"image/svg+xml"(), plot)
    outfile = joinpath(QQ_DIR, "julia-poisson-wide-production.svg")
    write(outfile, svg)
    @test startswith(svg, "<svg") && endswith(strip(svg), "</g></svg>")
    @test occursin("Simulation-rank residual Q–Q plot", svg)
    @test occursin("Missing responses omitted: 5", svg)
    headers = [match.captures[1] for match in eachmatch(
        r"""<text [^>]*font-size="13">([^<]+)</text>""", svg)]
    @test headers == ["a · poisson", "b · poisson", "c · poisson"]
    circles = [parse.(Float64, match.captures) for match in eachmatch(
        r"""<circle cx="([^"]+)" cy="([^"]+)" r="2.1" """, svg)]
    lines = [parse.(Float64, match.captures) for match in eachmatch(
        r"""<line x1="([^"]+)" y1="([^"]+)"\s+x2="([^"]+)" y2="([^"]+)" stroke="#8b5362"/>""", svg)]
    @test length(lines) == length(plot.panels)
    @test length(circles) == sum(p -> length(p.sample), plot.panels)
    start = 1
    for (i, panel) in enumerate(plot.panels)
        left = 65 + 260 * (i - 1)
        xlim = max(1.0, maximum(abs, panel.theoretical))
        ylim = max(1.0, maximum(abs, panel.sample))
        pixel_x(x) = left + 172 * (x + xlim) / (2xlim)
        pixel_y(y) = 245 - 169 * (y + ylim) / (2ylim)
        data_x(pixel) = 2xlim * (pixel - left) / 172 - xlim
        data_y(pixel) = 2ylim * (245 - pixel) / 169 - ylim
        stop = start + length(panel.sample) - 1
        for (pixel, x, y) in zip(circles[start:stop], panel.theoretical, panel.sample)
            @test pixel[1] ≈ pixel_x(x) atol=SVG_ATOL rtol=0
            @test pixel[2] ≈ pixel_y(y) atol=SVG_ATOL rtol=0
        end
        x1, y1, x2, y2 = lines[i]
        spec = first(oracle.line_groups[(case, i)])
        slope = Float64(oracle.lines.slope[spec])
        intercept = Float64(oracle.lines.intercept[spec])
        # Check at Julia's rendered endpoints in the original data coordinates.
        # The R viewport may use a different line segment on the same line.
        tol = SVG_ATOL * (2ylim / 169 + abs(slope) * 2xlim / 172)
        @test data_y(y1) ≈ intercept + slope * data_x(x1) atol=tol rtol=0
        @test data_y(y2) ≈ intercept + slope * data_x(x2) atol=tol rtol=0
        @test x1 < x2
        start = stop + 1
    end
end

rank_dir = joinpath(RUNTIME, "retained-rank-1229", "pin")
oracle = qq_oracle()
@testset "Frozen pinned R rank reports" begin
    @test length(unique(oracle.panels.case)) == 69
    for case in string.(unique(oracle.panels.case))
        frozen = qq_report(joinpath(rank_dir, case * "-ranks.csv"))
        plot = GM._retained_rank_qq(frozen)
        @test isequal(diagnostic_table(plot), diagnostic_table(frozen))
        check_panels(plot, case, oracle)
    end
    # The Julia plot helper must switch plotting-position formula after n = 10.
    small = qq_oracle("small-panel-")
    sizes = [10, 11, 3]
    labels = vcat([fill("n$n", n + 1) for n in sizes]...)
    ids = vcat([fill(i, n + 1) for (i, n) in enumerate(sizes)]...)
    values = vcat([vcat(collect(range(-2, 2; length = n)), missing) for n in sizes]...)
    rows = (; trait = labels, trait_id = ids, family = fill("poisson", length(ids)),
            residual = values, status = ifelse.(ismissing.(values), "missing_response", "ok"))
    report = GM._DiagnosticResidualReport(rows, nothing)
    check_panels(GM._retained_rank_qq(report), "plotting-position-cutoff", small)
end

if "--public" in ARGS
    recipes_path = joinpath(pwd(), "tools", "r_oracle", "retained_getlv.jl")
    recipes = read(recipes_path, String)
    delimiter = "root, scalar, poisson, binomial, rank_two = ARGS"
    @assert occursin(delimiter, recipes)
    include_string(Main, first(split(recipes, delimiter; limit = 2)), recipes_path)
    @testset "Ordinary retained response Q–Q" begin
        data = joinpath(RUNTIME, "poisson-training-frame-1229", "pin", "wide.csv")
        fit = retained_fit("poisson", "wide", "include", data)
        @test string.(fit.response_labels) == ["c", "b", "a"]
        report = diagnostic_table(predictive_check(fit; seed=4371))
        @test length(report.trait) == 360
        @test all(==("exact_family_cdf"), report.method)
        root = predictive_check(fit; type=:rootogram, seed=4371, nsim=3)
        root_rank = predictive_check(fit; type=:rootogram, residual_type=:simulation_rank,
                                     seed=4371, nsim=3)
        @test isequal(diagnostic_table(root), diagnostic_table(root_rank))
        for response in (nothing, "b")
            selector = response === nothing ? "full" : "selected"
            case = "poisson-wide-include-conditional-$selector"
            opts = (; response, seed = 4371)
            plot = predictive_check(fit; residual_type = :simulation_rank, ndraws = 3.0, opts...)
            report = residuals(fit; type = :simulation_rank, nsim = 3, opts...)
            @test isequal(diagnostic_table(plot), diagnostic_table(report))
            @test diagnostic_table(plot; table = :row_status) == diagnostic_table(report; table = :row_status)
            @test diagnostic_table(plot; table = :check_gllvmTMB) == diagnostic_table(report; table = :check_gllvmTMB)
            check_panels(plot, case, oracle)
            if response === nothing
                check_svg(plot, case, oracle)
            end
        end
        alias = predictive_check(fit; residual_type = "simulation_rank", seed = 4371, nsim = 3, trait = "b")
        explicit = predictive_check(fit; residual_type = :simulation_rank, seed = 4371, nsim = 3, response = "b")
        @test isequal(diagnostic_table(alias), diagnostic_table(explicit))
    end
end
