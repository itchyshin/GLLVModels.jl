using DelimitedFiles, GLLVModels, Random, Test
const GL = GLLVModels
out = only(ARGS)
fixture(tag, name, source = "pin") = readdlm(joinpath(out, source, "$tag-$name.tsv"), '\t', Any)

@testset "Pinned R Beta stream" begin
    for seed in (-7, 0, 13, 104, 30001)
        grid = readdlm(joinpath(out, "beta-kernel-$seed.tsv"), '\t', Float64)
        stream = GL._RUniformStream(seed)
        draws = [GL._r_beta!(stream, a, b) for (a, b) in zip(grid[:,1], grid[:,2])]
        @test all(isapprox.(draws, grid[:,3]; atol=0, rtol=5e-13))
        after = vec(readdlm(joinpath(out, "beta-kernel-after-$seed.txt"), Float64))
        @test [GL._r_uniform!(stream) for _ in 1:32] == after
    end
end

@testset "Ordinary grouped Beta post-fit methods" begin
    for file in readdir(joinpath(out, "pin"))
        @test read(joinpath(out, "pin", file)) == read(joinpath(out, "candidate", file))
    end
    labels = ["r1","r2","r3","r4"]
    formula = :(responses(r1,r2,r3,r4) ~ 1 + latent(1 | unit, d = 1, unique = false))
    matrix_formula = GL.StatsModels.Term(:value) ~ GL.StatsModels.ConstantTerm(1)
    for variant in ("complete", "masked")
        tag = "beta-$variant"
        input = fixture(tag, "input")
        units = String.(input[:,1])
        y = permutedims(map(x -> x == "NA" ? missing : Float64(x),input[:,2:end]))
        data = (; unit=units, r1=y[1,:],r2=y[2,:],r3=y[3,:],r4=y[4,:])
        observed = .!ismissing.(y)
        values = coalesce.(y,0.5)
        fit = gllvm(formula,data; unit=:unit,family=GL.Beta(),
                    missing=miss_control(response="include"))
        @test fit isa GL.BetaGroupedFit
        @test fit.converged
        @test all(x -> 1 < x < 30, fit.φ[fit.group])
        ref_lik = parse(Float64,only(readlines(joinpath(out,"pin","$tag-loglik.txt"))))
        @test fit.loglik ≈ ref_lik atol=1e-8
        native = only(eachrow(readdlm(joinpath(out, "$tag-native.tsv"), '\t', Float64)))
        @test loglikelihood(fit) ≈ native[1] atol=1e-8 rtol=0
        @test nobs(fit, values; mask=observed) == Int(native[2])
        legacy = gllvm(matrix_formula,values,(; unit=units); family=GL.Beta(),K=1,disp_group=:species,mask=observed)
        @test fit.loglik == legacy.loglik
        mu = predict(fit,values; mask=observed)
        @test mu ≈ Float64.(fixture(tag,"means")) atol=1e-9
        @test GL._bridge_grouped_dispersion(fit) ≈ readdlm(joinpath(out,"pin","$tag-dispersion.txt"),Float64)[:] atol=1e-9
        named = (; y,response_names=labels,unit_names=units)
        fitted_view = fitted(fit; named...,format=:r_matrix)
        @test fitted_view.rownames == labels
        @test collect(fitted_view.colnames) == units
        @test Matrix(fitted_view) ≈ Float64.(fixture(tag,"means")) atol=1e-9
        prediction = predict(fit; named...,type=:link,format=:r_table)
        ref_link = fixture(tag,"link-table")
        @test prediction.trait == ref_link[:,1]
        @test prediction.unit == ref_link[:,2]
        @test prediction.est ≈ Float64.(ref_link[:,3]) atol=1e-10
        @test_throws ArgumentError predict(fit; named...,newdata=(;))
        for (accessor, alias, table) in ((extract_residual_cov,getResidualCov,"covariance"),
                                          (extract_residual_cor,getResidualCor,"correlation"))
            report = accessor(fit; y, response_names=labels, format=:r_matrix)
            @test report.rownames == labels
            @test collect(report.colnames) == labels
            @test Matrix(report) ≈ Float64.(fixture(tag,table)) atol=1e-10
            @test Matrix(report) == alias(fit; y=values, mask=observed)
            @test accessor(fit; y, level="unit_obs") === nothing
            @test_throws ArgumentError accessor(fit; y, level=:cluster)
        end
        opts = (; named...,rule=:gllvmtmb_julia)
        sim = simulate(fit; opts...,nsim=3,seed=104)
        draws = Matrix(sim)
        ref_draws = fixture(tag,"sim")
        keep = repeat(vec(observed),1,3)
        @test sim.rownames == ref_draws[:,1]
        @test sim.colnames == ("sim_1","sim_2","sim_3")
        @test .!ismissing.(draws) == keep
        @test all(isapprox.(draws[keep],Float64.(ref_draws[:,2:end][keep]); atol=1e-12,rtol=5e-13))
        @test isequal(draws,simulate(fit; merge(opts,(; y=values))...,mask=observed,
                                     nsim=3,seed=104,format=:matrix))
        @test isequal(vec(Matrix(simulate(fit; opts...,seed=104))),draws[:,1])
        @test isequal(simulate(fit; opts...,nsim=3,seed=104,format=:array),
                      reshape(draws,size(y)...,3))
        @test_throws ArgumentError simulate(fit; opts...,condition_on_RE=false)
        @test_throws ArgumentError simulate(fit; opts...,newdata=(;))
        @test_throws ArgumentError simulate(fit; opts...,seed=104,rng=Xoshiro(14))
        @test_throws ArgumentError simulate(fit; opts...,nsim=0)
        bad = copy(values)
        bad[1,1] = 1
        @test_throws ArgumentError simulate(fit; merge(opts,(; y=bad))..., mask=observed)
        @test variant == "complete" || count(!, observed) == 6

        for kind in (:response,:pearson)
            report = residuals(fit; opts...,type=kind)
            @test report.rownames == labels
            @test collect(report.colnames) == units
            @test .!ismissing.(Matrix(report)) == observed
            @test Float64.(report[observed]) ≈ Float64.(fixture(tag,"resid-$kind")[observed]) atol=1e-10
        end
        @test isequal(Matrix(residuals(fit; opts...)),Matrix(residuals(fit; opts...,type=:response)))
        old = residuals(fit,values; mask=observed,type=:pearson)
        @test old[observed] ≈ Float64.(fixture(tag,"resid-pearson")[observed]) atol=1e-10
        for scale in (:normal,:uniform)
            report = diagnostic_table(residuals(fit; opts...,type=:simulation_rank,nsim=3,seed=104,scale))
            ref_rank = fixture(tag,"ranks-$scale")
            @test report.var".row" == Int.(ref_rank[:,1])
            @test report.trait == ref_rank[:,2]
            @test report.unit == ref_rank[:,3]
            @test report.family == ref_rank[:,4]
            @test report.observed == vec(y)[vec(observed)]
            @test all(isapprox.(report.observed,Float64.(ref_rank[:,5]); atol=0,rtol=5e-15))
            @test report.u ≈ Float64.(ref_rank[:,6]) atol=1e-12
            @test report.residual ≈ Float64.(ref_rank[:,7]) atol=1e-12
            chosen = diagnostic_table(residuals(fit; opts...,type=:simulation_rank,ndraws=3,
                                                seed=104,scale,response="r4"))
            @test isequal(chosen,map(v -> v[report.trait .== "r4"],report))
            println(tag," ",scale," maximum rank difference ",
                    maximum(abs.(report.residual .- Float64.(ref_rank[:,7]))))
        end
    end
end
