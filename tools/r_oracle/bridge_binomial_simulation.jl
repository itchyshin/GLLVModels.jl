using DelimitedFiles, GLLVModels, Random, Test
const GL = GLLVModels
out = only(ARGS)
fixture(name) = readdlm(joinpath(out, "pin", "$name.tsv"), '\t', Any)

@testset "R 4.5.3 Binomial draw and stream oracle" begin
    for seed in (-7, 0, 1, 13, 104, 119, 1226, 30001)
        grid = readdlm(joinpath(out, "kernel-$seed.tsv"), '\t', Float64)
        stream = GL._RUniformStream(seed)
        counts = [GL._r_binomial!(stream, Int(size), p) for (size, p) in zip(grid[:, 1], grid[:, 2])]
        @test counts == grid[:, 3]
        expected = vec(readdlm(joinpath(out, "uniform-$seed.txt"), Float64))
        @test [GL._r_uniform!(stream) for _ in 1:32] == expected
    end
end

@testset "Ordinary Binomial conditional simulation and ranks" begin
    for file in readdir(joinpath(out, "pin"))
        endswith(file, ".tsv") || continue
        @test read(joinpath(out, "pin", file)) == read(joinpath(out, "naming", file))
    end
    input = fixture("input")
    units = String.(input[:, 1])
    s1, f1, s2, s3, s4 = eachcol(Int.(input[:, 2:6]))
    y = permutedims(hcat(s1, s2, s3, s4))
    N = fill(1, size(y))
    N[1, :] = s1 .+ f1
    data = (; unit = units, s1, f1, s2, s3, s4)
    labels = ["r1", "r2", "r3", "r4"]
    opts = (; y, N, rule = :gllvmtmb_julia, response_names = labels, unit_names = units)
    formula = :(responses(r1 = cbind(s1,f1), r2=s2, r3=s3, r4=s4) ~
                1 + latent(1 | unit, d = 1, unique = false))
    matrix_formula = GL.StatsModels.Term(:value) ~ GL.StatsModels.ConstantTerm(1)
    for (name, link) in (("logit", GL.LogitLink()), ("probit", GL.ProbitLink()),
                         ("cloglog", GL.CLogLogLink()))
        fit = if name == "logit"
            gllvm(formula, data; unit = :unit, family = GL.Binomial())
        else
            gllvm(matrix_formula, y, (; unit = units); family = GL.Binomial(), K = 1, N, link)
        end
        @test fit isa GL.BinomialFit
        if name == "logit"
            old_formula = :(traits(r1 = cbind(s1,f1), s2, s3, s4) ~
                            1 + latent(1 | unit, d = 1, unique = false))
            legacy = gllvm(old_formula, data; unit = :unit, family = GL.Binomial())
            @test fit.loglik == legacy.loglik
            @test predict(fit, y; N) == predict(legacy, y; N)
        end
        @test predict(fit, y; N) ≈ Float64.(fixture("$name-prob")) atol=1e-9
        oracle = fixture("$name-sim")
        sim = simulate(fit; opts..., nsim = 3, seed = 104)
        draws = Matrix(sim)
        @test sim.rownames == oracle[:, 1]
        @test sim.colnames == ("sim_1", "sim_2", "sim_3")
        @test draws == Float64.(oracle[:, 2:end])
        @test vec(Matrix(simulate(fit; opts..., seed = 104))) == draws[:, 1]
        @test simulate(fit; opts..., nsim = 3, seed = 104, format = :array) ==
              reshape(draws, size(y)..., 3)
        @test_throws ArgumentError simulate(fit; opts..., seed = 104, rng = Xoshiro(19))
        @test_throws ArgumentError simulate(fit; opts..., newdata = (;))
        @test_throws ArgumentError simulate(fit; opts..., condition_on_RE = false)
        @test_throws ArgumentError simulate(fit; opts..., nsim = 0)
        @test_throws DimensionMismatch simulate(fit; merge(opts, (; N = N[:, 1:2]))...)
        @test_throws ArgumentError simulate(fit; merge(opts, (; N = zero(N)))...)
        missing_y = Matrix{Union{Missing,Int}}(y)
        missing_y[1, 3] = missing
        @test_throws ArgumentError simulate(fit; merge(opts, (; y = missing_y, mask = trues(size(y))))...)
        for scale in (:normal, :uniform)
            table = diagnostic_table(residuals(fit; opts..., type = :simulation_rank, nsim = 3,
                                               seed = 104, scale))
            ref = fixture("$name-rank-$scale")
            @test table.var".row" == Int.(ref[:, 1])
            @test table.trait == ref[:, 2]
            @test table.unit == ref[:, 3]
            @test table.family == ref[:, 4]
            @test table.observed == ref[:, 5] == vec(y)
            @test table.status == ref[:, 6]
            @test table.u ≈ Float64.(ref[:, 7]) atol=1e-12
            @test table.residual ≈ Float64.(ref[:, 8]) atol=1e-12
            selected = diagnostic_table(residuals(fit; opts..., response = "r1",
                                                  ndraws = 3, seed = 104, scale))
            @test isequal(selected, map(v -> v[table.trait .== "r1"], table))
            println(name, " ", scale, " maximum rank difference ",
                    maximum(abs.(table.residual .- Float64.(ref[:, 8]))))
        end
        @test size(simulate(fit, length(units); N, rng = Xoshiro(19))) == size(y)
        @test size(residuals(fit, y; N, rng = Xoshiro(19))) == size(y)
    end
end


@testset "Masked grouped Binomial fits versus native TMB" begin
    input = fixture("input")
    unit = String.(input[:, 1])
    s, f, s2, s3, s4 = eachcol(Int.(input[:, 2:end]))
    s1 = Vector{Union{Missing,Int}}(s)
    f1 = copy(f)
    formula = :(responses(r1 = cbind(s1,f1), r2 = s2, r3 = s3, r4 = s4) ~
                1 + latent(1 | unit, d = 1, unique = false))
    fits = GL.BinomialFit[]
    for case in ("missing_success", "zero_trials")
        if case == "missing_success"
            s1[3] = missing
        else
            s1[3] = f1[3] = 0
        end
        fit = gllvm(formula, (; unit, s1, f1, s2, s3, s4); unit = :unit, family = GL.Binomial())
        push!(fits, fit)
        r_likelihood, r_count = parse.(Float64, readlines(joinpath(out, "$case-tmb-fit.txt")))
        @test fit.converged
        @test r_count == 399
        @test fit.loglik ≈ r_likelihood atol=1e-8
        println(case, " absolute likelihood difference ", abs(fit.loglik - r_likelihood))
    end
    @test fits[1].loglik == fits[2].loglik
    @test fits[1].Λ * fits[1].Λ' == fits[2].Λ * fits[2].Λ'
end
