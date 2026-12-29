using DelimitedFiles, GLLVModels, Test
using Distributions: Poisson

out, fixture = ARGS
seed = 4371

function poisson_plot_data(layout)
    rows, header = readdlm(joinpath(fixture, "$layout.csv"), ',', Any; header=true)
    cols = Tuple(Symbol.(vec(header)))
    data = map(enumerate(cols)) do (j, col)
        col === :response && return string.(rows[:, j])
        return map(x -> x == "NA" ? missing : Int(x), rows[:, j])
    end
    return NamedTuple{cols}(Tuple(data))
end

function compare_diagnostic(table, filename; atol=2e-12)
    expected, header = readdlm(joinpath(out, "pin", filename * ".tsv"), '\t', Any; header=true)
    @test keys(table) == Tuple(Symbol.(vec(header)))
    @test size(expected, 2) == length(keys(table))
    @test size(expected, 1) == length(first(table))
    for (j, col) in enumerate(values(table))
        @test all(zip(col, expected[:, j])) do (actual, ref)
            if ref == "NA"
                ismissing(actual)
            elseif ref isa Real && actual isa Real
                isapprox(actual, ref; rtol=0, atol)
            elseif ref in ("TRUE", "FALSE") && actual isa Bool
                actual == (ref == "TRUE")
            else
                string(actual) == string(ref)
            end
        end
    end
end

@testset "Retained Poisson predictive plot modes" begin
    for path in filter(endswith(".tsv"), readdir(joinpath(out, "pin")))
        @test read(joinpath(out, "pin", path)) == read(joinpath(out, "naming", path))
    end
    wide = poisson_plot_data("wide")
    long = poisson_plot_data("long")
    form = :(responses(c,b,a) ~ 1 + latent(1 | unit, d=1, unique=false))
    for layout in ("wide", "long"), missing_policy in ("include", "drop")
        @testset "$layout $missing_policy" begin
            missing = miss_control(response=missing_policy)
            fit = if layout == "wide"
                gllvm(form, wide; family=Poisson(), unit=:unit, keep_data=true, missing)
            else
                gllvm(@formula(count ~ 1), long; K=1, family=Poisson(), response=:response,
                      unit=:unit, keep_data=true, missing)
            end
            @test nobs(fit) == 355
            figname = "$layout-$missing_policy"
            options = (; seed, nsim=13)
            exact = predictive_check(fit; response="c", options...)
            compare_diagnostic(diagnostic_table(exact), "$figname-qq-exact"; atol=1.5e-4)
            qq = predictive_check(fit; type=:rq_qq, residual_type=:simulation_rank, response="c", options...)
            compare_diagnostic(diagnostic_table(qq), "$figname-qq"; atol=3e-12)
            for stat in (:mean, :median, :zero_fraction)
                plot = predictive_check(fit; type=:stat_grouped, stat, options...)
                compare_diagnostic(diagnostic_table(plot), "$figname-$stat")
                svg = sprint(show, MIME"image/svg+xml"(), plot)
                @test occursin("<svg", svg)
            end
            root = predictive_check(fit; type=:rootogram, max_count=6, response=["a","c"], options...)
            compare_diagnostic(diagnostic_table(root), "$figname-root")
            density = predictive_check(fit; type=:dens_overlay, response="b", options...)
            compare_diagnostic(diagnostic_table(density), "$figname-density")
            svg = sprint(show, MIME"image/svg+xml"(), density)
            @test occursin("<svg", svg)
            if layout == "wide" && missing_policy == "include"
                @test length(density.curves) == 1
                curve = only(density.curves)
                for (i, source) in ((1, :simulated), (2, :observed))
                    ref, _ = readdlm(joinpath(out,"pin","density-layer-$i.tsv"), '\t', Float64; header=true)
                    @test getproperty(curve, source).x ≈ ref[:, 1] atol=2e-12 rtol=0
                    @test getproperty(curve, source).y ≈ ref[:, 2] atol=5e-5 rtol=0
                end
                ref_levels, _ = readdlm(joinpath(out, "pin", "marginal-unit-levels.tsv"),
                                         '\t', Any; header=true)
                ref_loadings, _ = readdlm(joinpath(out, "pin", "marginal-loadings.tsv"),
                                           '\t', Float64; header=true)
                loadings = Matrix(getLoadings(fit))
                @test size(loadings) == size(ref_loadings)
                signs = [sign(loadings[1] * ref_loadings[1])]
                @test abs(only(signs)) == 1
                @test loadings .* only(signs) ≈ ref_loadings atol=5e-5 rtol=0
                marginal = predictive_check(fit; type=:stat_grouped, group=:family, stat=:mean,
                                            condition_on_RE=false, level_order=string.(vec(ref_levels)),
                                            loading_signs=signs, options...)
                compare_diagnostic(diagnostic_table(marginal), "$figname-marginal-family")
                write(joinpath(out, "poisson-density-julia.svg"), svg)
            end
        end
    end

    @testset "Weighted retained wide fit" begin
        weights = [u % 5 == 0 ? 0.0 : 0.5 + (u % 4) / 4 for u in wide.unit]
        fit = gllvm(form, wide; family=Poisson(), unit=:unit, keep_data=true,
                    missing=miss_control(response="include"), weights)
        @test nobs(fit) == 355
        @test_throws ArgumentError loglikelihood(fit)
        @test_throws ArgumentError vcov(fit)
        @test_throws ArgumentError gllvm(form, wide; family=Poisson(), unit=:unit,
                                         keep_data=true, weights=weights[1:end-1])
        for kind in (:rq_qq, :rootogram, :stat_grouped, :dens_overlay)
            plot = predictive_check(fit; type=kind, nsim=5, seed, max_count=6)
            compare_diagnostic(diagnostic_table(plot), "weighted-$kind";
                               atol=kind === :rq_qq ? 1.5e-4 : 2e-12)
        end
        rows = diagnostic_table(residuals(fit; type=:randomized_quantile, seed))
        zero_units = repeat(weights .== 0; inner=3)
        measured = vec(.!ismissing.(fit.responses))
        @test count(identity, zero_units .& measured) > 0
        @test all(==("ok"), rows.status[zero_units .& measured])
        @test all(==("missing_response"), rows.status[.!measured])
        @test_throws ArgumentError predictive_check(fit; type=:stat_grouped, group=:unit)
    end
end
