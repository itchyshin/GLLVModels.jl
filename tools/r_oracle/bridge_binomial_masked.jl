using DelimitedFiles, GLLVModels, Random, Test
const GL = GLLVModels
out = only(ARGS)
read_fixture(tag, file, T = Any) =
    readdlm(joinpath(out, tag, "$file.tsv"), '\t', T)

@testset "Masked grouped Binomial fit and conditional simulation" begin
    data = read_fixture("candidate", "input")
    units = String.(data[:, 1])
    s1, f1, s2, s3, s4 = eachcol(map(x -> x == "NA" ? missing : Int(x), data[:, 2:6]))
    y = permutedims(hcat(s1, s2, s3, s4))
    observed = Bool.(read_fixture("candidate", "mask", Int))
    y[.!observed] .= missing
    placeholder = coalesce.(y, 0)
    labels = ["r1", "r2", "r3", "r4"]
    form = :(responses(r1 = cbind(s1, f1), r2 = s2, r3 = s3, r4 = s4) ~
             1 + latent(1 | unit, d = 1, unique = false))
    matrix_form = GL.StatsModels.Term(:value) ~ GL.StatsModels.ConstantTerm(1)
    opts = (; rule = :gllvmtmb_julia, nsim = 3, seed = 104,
             response_names = labels, unit_names = units)
    for (tag, link) in (("logit", GL.LogitLink()), ("probit", GL.ProbitLink()),
                        ("cloglog", GL.CLogLogLink()))
        trials = read_fixture("candidate", "$tag-trials", Int)
        fit = if tag == "logit"
            gllvm(form, (; unit = units, s1, f1, s2, s3, s4); family = GL.Binomial(), unit = :unit)
        else
            gllvm(matrix_form, y, (; unit = units); family = GL.Binomial(), K = 1, N = trials, link)
        end
        @test fit.converged
        loglik(source) = parse(Float64, first(readlines(joinpath(out, source, "$tag-loglik.txt"))))
        @test loglik("pin") == loglik("candidate")
        @test fit.loglik ≈ loglik("candidate") atol=1e-9
        probabilities = predict(fit, placeholder; N = trials, mask = observed)
        target = read_fixture("candidate", "$tag-probabilities", Float64)
        @test target == read_fixture("pin", "$tag-probabilities", Float64)
        @test probabilities ≈ target atol=1e-10

        simulations = simulate(fit; opts..., y, N = trials)
        draws = Matrix(simulations)
        target_draws = read_fixture("candidate", "$tag-draws")
        @test simulations.rownames == target_draws[:, 1]
        measured = repeat(vec(observed), 1, 3)
        @test .!ismissing.(draws) == measured
        @test draws[measured] == target_draws[:, 2:end][measured]
        @test isequal(draws, Matrix(simulate(fit; opts..., y = placeholder, N = trials, mask = observed)))

        missing_trials = Matrix{Union{Missing,Int}}(trials)
        missing_trials[.!observed] .= missing
        @test isequal(draws, Matrix(simulate(fit; opts..., y, N = missing_trials)))
        missing_trials[1, 1] = missing
        @test_throws ArgumentError simulate(fit; opts..., y, N = missing_trials)
        bad = copy(trials)
        bad[1, 1] = 0
        @test_throws ArgumentError simulate(fit; opts..., y, N = bad)
        bad[1, 1] = -1
        @test_throws ArgumentError simulate(fit; opts..., y, N = bad)

        for scale in (:normal, :uniform)
            report = diagnostic_table(residuals(fit; opts..., y, N = trials, scale))
            target_rank = read_fixture("candidate", "$tag-ranks-$scale")
            @test report.var".row" == Int.(target_rank[:, 1]) == findall(vec(observed))
            @test report.trait == target_rank[:, 2]
            @test report.unit == target_rank[:, 3]
            @test report.observed == target_rank[:, 4]
            @test report.u ≈ Float64.(target_rank[:, 5]) atol=1e-12
            @test report.residual ≈ Float64.(target_rank[:, 6]) atol=1e-12
            selected = diagnostic_table(residuals(fit; opts..., y, N = trials, scale, response = "r1"))
            @test isequal(selected, map(v -> v[report.trait .== "r1"], report))
            println(tag, " ", scale, " maximum rank difference ",
                    maximum(abs.(report.residual .- Float64.(target_rank[:, 6]))))
        end
        if tag == "logit"
            known_trials = read_fixture("candidate", "logit-known-masked-trials", Int)
            known_target = read_fixture("candidate", "logit-known-masked-draws")
            known_draws = Matrix(simulate(fit; opts..., y, N = known_trials))
            @test ismissing.(known_draws) == ismissing.(draws)
            @test known_draws[measured] == known_target[measured]
            @test known_draws[measured] != draws[measured]
        end
    end
end
