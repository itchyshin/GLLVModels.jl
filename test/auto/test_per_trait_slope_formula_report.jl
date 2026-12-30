using DelimitedFiles, GLLVModels, Test
using GLLVModels: Tables

@testset "ordinary Gaussian diagonal slope formula and report" begin
    dir = joinpath(@__DIR__, "..", "fixtures", "per_trait_slope_sd")
    data = readdlm(joinpath(dir, "per_trait_slope_sd.csv"), ',', Float64; skipstart=1)
    expected, heading = readdlm(joinpath(dir, "formula_slope_report.tsv"), '\t', Any; header=true)
    names = Symbol.(vec(heading))
    wide = (; unit=Int.(data[:, 1]), x=data[:, 2], t1=data[:, 3], t2=data[:, 4], t3=data[:, 5])
    long = (; unit=reverse(repeat(wide.unit, 3)), x=reverse(repeat(wide.x, 3)),
             response=reverse(repeat(["t1", "t2", "t3"]; inner=length(wide.unit))),
             value=reverse(vec(data[:, 3:5])))
    formula_w = :(responses(t1, t2, t3) ~ 1 + indep(1 + x | unit))
    formula_l = :(value ~ 0 + response + indep(1 + x | unit))
    for (layout, fit) in (("wide", gllvm(formula_w, wide; unit=:unit)),
                          ("long", gllvm(formula_l, long; response=:response, unit=:unit)))
        @test fit.fit.converged
        for scale in ("sd", "variance")
            ref = [NamedTuple{Tuple(names)}(Tuple(row)) for row in eachrow(expected)
                   if first(row) == layout && last(row) == scale]
            @test nobs(fit) == first(ref).measured
            @test loglikelihood(fit) ≈ first(ref).loglik atol=1e-6 rtol=0
            report = slope_sd_ci(fit; level=0.90, scale)
            @test !report.calibrated && !report.rr_B_slope_present && report.level == 0.90
            @test length(report) == 3 && Tuple(Tables.columnnames(first(report))) == Tuple(names[4:end])
            for (actual, oracle) in zip(report, ref)
                for name in keys(actual)
                    if name in (:estimate, :lower, :upper, :total_sd, :total_lower,
                                :total_upper, :theta, :se_theta)
                        @test getproperty(actual, name) ≈ getproperty(oracle, name) atol=1e-5 rtol=0
                    else
                        @test getproperty(actual, name) == getproperty(oracle, name)
                    end
                end
            end
            printed = sprint(show, MIME"text/plain"(), report)
            @test split(printed, '\n')[1:5] == readlines(joinpath(dir, "formula_$(scale)_heading.txt"))
            @test occursin("t1", printed)
            @test occursin("wald_uncalibrated", printed)
        end
        @test_throws ArgumentError slope_sd_ci(fit; scale=:log)
        @test_throws ArgumentError slope_sd_ci(fit; level=true)
    end
    @test_throws ArgumentError gllvm(formula_w, wide; unit=:x)
    @test_throws ArgumentError gllvm(formula_w, wide; weights=ones(length(wide.x)))
    bad_x = copy(long.x)
    bad_x[1] += 10
    @test_throws ArgumentError gllvm(formula_l, merge(long, (; x=bad_x)); response=:response, unit=:unit)
end
