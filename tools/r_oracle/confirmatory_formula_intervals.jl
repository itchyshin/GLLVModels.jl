using DelimitedFiles, GLLVModels, Statistics, Test

length(ARGS) == 3 || error("Usage: confirmatory_formula_intervals.jl INPUT PIN NAMING_CANDIDATE")
input, pin, candidate = ARGS
raw, _ = readdlm(input, ',', Float64; header=true)
Y = raw[:,2:4] .- mean(raw[:,2:4]; dims=1)
wide = (unit=Int.(raw[:,1]), a=Y[:,1], b=Y[:,2], c=Y[:,3])
long = map(reverse, (unit=repeat(wide.unit,3),
                     response=repeat(["a","b","c"]; inner=size(Y,1)), value=vec(Y)))
pins = reshape([.65, NaN, NaN], 3, 1)
wf = :(responses(a,b,c) ~ 0 + latent(1 | unit,d=1,unique=false))
lf = :(value ~ 0 + latent(0 + response | unit,d=1,unique=false))

function oracle_table(path, key)
    raw, header = readdlm(joinpath(path, "$key.tsv"), '\t', Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(raw)))
end

function compare_interval_table(got, key; tolerance=1e-6)
    max_error = 0.0
    for path in (pin, candidate)
        expected = oracle_table(path, key)
        @test keys(got) == keys(expected)
        for field in keys(expected)
            julia = got[field]
            r = expected[field]
            @test length(julia) == length(r)
            if field in (:estimate, :se, :lower, :upper, :null_region_lo, :null_region_hi)
                @test ismissing.(julia) == (r .== "NA")
                positions = findall(!=("NA"), r)
                delta = maximum(abs, julia[positions] - Float64.(r[positions]); init=0.)
                max_error = max(max_error, delta)
                @test delta < tolerance
            elseif field === :unreliable
                @test isequal(julia, [flag == "NA" ? missing : flag == "TRUE" for flag in r])
            elseif field in (:pinned, :pd_hessian)
                @test julia == (r .== "TRUE")
            else
                @test julia == r
            end
        end
    end
    println(key, " maximum numeric gap ", max_error)
end

@testset "Confirmatory formula loading intervals" begin
    for (key, data, formula, selector) in (("wide", wide, wf, (;) ),
                                          ("long", long, lf, (; response=:response)))
        fit = gllvm(formula, data; selector..., lambda_constraint=(unit=pins,), g_tol=1e-8)
        skipped = gllvm(formula, data; selector..., lambda_constraint=pins, se=false, g_tol=1e-8)
        @test fit.fit.converged && skipped.fit.converged
        @test fit.fit.pars.Λ == skipped.fit.pars.Λ
        @test loglikelihood(fit) == loglikelihood(skipped)
        wald = loading_ci(fit; conf_level=.9)
        @test isequal(wald, loading_ci(fit.fit; y=fit.responses, response_names=fit.traits, conf_level=.9))
        compare_interval_table(wald, "$key-wald")
        compare_interval_table(loading_ci(fit; method="wald_asym", conf_level=.9), "$key-wald-asym")
        skipped_wald = @test_logs (:warn, r"Wald loading intervals are unavailable") loading_ci(skipped; conf_level=.9)
        compare_interval_table(skipped_wald, "$key-wald-skipped")
        compare_interval_table(loading_ci(fit; method=:profile, level="B", conf_level=.9), "$key-profile")
        compare_interval_table(loading_ci(skipped; method="profile", conf_level=.9), "$key-profile-skipped")
        flags = flag_unreliable_loadings(fit; method=:profile, conf_level=.9, null_region=(-.65,-.55))
        compare_interval_table(flags, "$key-flags")
        @test isequal(flags.unreliable, [missing,false,true])
        fallback = loading_profile(skipped; conf_level=.9)
        r_grid = oracle_table(pin, "$key-fallback-grid")
        @test [row.i for row in fallback.table] == r_grid.i
        @test [row.profile_value for row in fallback.table] ≈ Float64.(r_grid.profile_value) atol=1e-7 rtol=0
        @test [row.delta_deviance for row in fallback.table] ≈ Float64.(r_grid.delta_deviance) atol=1e-5 rtol=0
        @test_throws ArgumentError loading_ci(fit; method=:profile, loading_scale=:standardized)
        @test_throws ArgumentError loading_ci(fit; method=:profile, level=:unit_obs)
        @test_throws ArgumentError loading_ci(fit; method=missing)
        @test_throws ArgumentError loading_ci(fit; method=:profile, loading_scale=missing)
    end
    for (key, zero) in (("structural-zero", NaN), ("explicit-zero", 0.0))
        formula = :(responses(a,b,c) ~ 0 + latent(1 | unit,d=2,unique=false))
        fit = gllvm(formula, wide; lambda_constraint=hcat(pins,[zero,.4,NaN]), g_tol=1e-8)
        @test fit.fit.converged
        intervals = loading_ci(fit; method=:profile, conf_level=.9)
        compare_interval_table(intervals, key; tolerance=5e-5)
        @test intervals.estimate[4] == intervals.lower[4] == intervals.upper[4] == 0
        @test intervals.pinned[4] == iszero(zero)
        flags = flag_unreliable_loadings(fit; method=:profile, conf_level=.9)
        compare_interval_table(flags, "$key-flags"; tolerance=5e-5)
        @test isequal(flags.unreliable[4], iszero(zero) ? missing : true)
    end
end
