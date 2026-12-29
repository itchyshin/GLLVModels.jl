using GLLVModels, Distributions, Test, Logging

root, fixture, out = ARGS
function read_table(file, delimiter='\t')
    lines = readlines(file)
    labels = Symbol.(split(first(lines), delimiter))
    values = permutedims(reduce(hcat, split.(lines[2:end], delimiter)))
    return NamedTuple{Tuple(labels)}(Tuple(String.(col) for col in eachcol(values)))
end
oracle(name) = read_table(joinpath(root, name * ".tsv"))

function check_table(actual, expected)
    @test keys(actual) == keys(expected)
    for key in keys(actual)
        column = getproperty(actual, key)
        ref = getproperty(expected, key)
        if eltype(column) <: Integer
            @test column == parse.(Int, ref)
        elseif eltype(column) <: AbstractFloat
            @test column ≈ parse.(Float64, ref) atol=5e-14 rtol=0
        else
            @test column == ref
        end
    end
end

raw = read_table(fixture, ',')
value = Vector{Union{Float64,Missing}}(parse.(Float64, raw.value))
value[[3, 78, 142]] .= missing
data = (; raw.unit, raw.response, raw.isdm_source, value,
        env=parse.(Float64, raw.env), obs=parse.(Float64, raw.obs),
        log_support=parse.(Float64, raw.log_support))
family = isdm_sources(
    literature=isdm_source(Poisson(); observation=:(~ 1 + obs)),
    survey=(Binomial(), CLogLogLink()),
    gbif=isdm_source(Poisson(); observation=:(~ 1 + obs)),
)
formula = :(value ~ 0 + response + response & env + offset(log_support) +
            latent(0 + response | unit, d=1, unique=false))
fit = @test_logs (:warn, r"dropped 3 row") min_level=Logging.Warn gllvm(formula, data; family)
seed = 1924
nsim = 13
function render(plot, name)
    svg = repr(MIME"image/svg+xml"(), plot)
    write(joinpath(out, name * ".svg"), svg)
    return svg
end

@testset "Pinned integrated-source predictive checks" begin
    @test fit.converged && nobs(fit) == 177
    capped = predictive_check(fit; type=:rootogram, ndraws=nsim, seed, max_count=4)
    table = diagnostic_table(capped)
    check_table(table, oracle("rootogram-capped"))
    @test sum(table.observed) == count(==(2), fit.table.fid)
    @test sum(table.expected) ≈ sum(table.observed)
    automatic = predictive_check(fit; type=:rootogram, nsim, seed)
    check_table(diagnostic_table(automatic), oracle("rootogram-auto"))
    selected = predictive_check(fit; type=:rootogram, nsim, seed, max_count=4, response="sp2")
    check_table(diagnostic_table(selected), oracle("rootogram-selected"))
    @test_throws ArgumentError predictive_check(fit; type=:rootogram, nsim, seed, max_count=-1)
    @test_throws ArgumentError predictive_check(fit; type=:rootogram, nsim, seed, response="unknown")
    @test diagnostic_table(capped; table=:row_status).n == [12]
    svg = render(capped, "rootogram-julia")
    bars = collect(eachmatch(r"""class="count-bin" x="[^"]+" y="([^"]+)"\s+width="[^"]+" height="([^"]+)\"""", svg))
    oracle_bars = oracle("rootogram-bars")
    @test length(bars) == length(oracle_bars.x) == 12
    @test oracle_bars.trait == table.trait
    @test oracle_bars.family == table.family
    @test parse.(Int, oracle_bars.x) == table.count .+ 1
    factor = 65 / max(1.0, maximum(abs, table.root_diff))
    # The renderer uses two panels on the same row and a baseline at 141.
    @test [parse(Float64, m[1]) for m in bars] ≈ 141 .- factor .* parse.(Float64, oracle_bars.ymax)
    @test [parse(Float64, m[2]) for m in bars] ≈ factor .*
        (parse.(Float64, oracle_bars.ymax) .- parse.(Float64, oracle_bars.ymin))

    for stat in (:mean, :median, :zero_fraction)
        plot = predictive_check(fit; type=:stat_grouped, group=:family, stat, nsim, seed)
        check_table(diagnostic_table(plot), oracle("stat-grouped-$stat"))
        svg = render(plot, "grouped-$stat-julia")
        @test length(collect(eachmatch(r"class=\"simulation-interval\"", svg))) == 2
        @test length(collect(eachmatch(r"class=\"observed-statistic\"", svg))) == 2
    end
    @test_throws ArgumentError predictive_check(fit; type=:stat_grouped, group=:unit, nsim, seed)
    @test_throws ArgumentError predictive_check(fit; type=:stat_grouped, stat=:variance, nsim, seed)
    @test diagnostic_table(predictive_check(fit; type=:stat_grouped, group=:response, nsim, seed)) ==
        diagnostic_table(predictive_check(fit; type=:stat_grouped, nsim, seed))
    by_row = diagnostic_table(predictive_check(fit; type=:stat_grouped, group=Symbol(".row"), nsim, seed))
    @test by_row.group == string.(1:177)
    @test by_row.observed == fit.table.y

    density = predictive_check(fit; type=:dens_overlay, response="sp2", nsim, seed)
    check_table(diagnostic_table(density), oracle("density-inputs"))
    panel = only(density.curves)
    @test panel.label == "sp2"
    for (index, curve) in enumerate((panel.simulated, panel.observed))
        expected = oracle("density-layer-$index")
        @test curve.x ≈ parse.(Float64, expected.x) atol=5e-14 rtol=0
        diff = maximum(abs, curve.y .- parse.(Float64, expected.density))
        println("Density layer $index maximum gap: $diff")
        @test diff < 1e-11
    end
    svg = render(density, "density-julia")
    @test occursin("observed-density", svg) && occursin("simulated-density", svg)
    complete = predictive_check(fit; type=:dens_overlay, nsim, seed)
    @test getproperty.(complete.curves, :label) == sort(unique(raw.response))
    @test length(diagnostic_table(complete).draw) == 177 * (nsim + 1)
    @test_throws ArgumentError predictive_check(fit; type=:bad, nsim, seed)
end
