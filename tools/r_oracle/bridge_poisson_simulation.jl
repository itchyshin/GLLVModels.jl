using DelimitedFiles, GLLVModels, Random, Test
const GL = GLLVModels
out, fixtures = ARGS

@testset "R Poisson draw and stream oracle" begin
    for seed in (-7, 0, 1, 13, 104, 119, 1226, 30001)
        fixture = readdlm(joinpath(out, "kernel-$seed.tsv"), '\t', Float64)
        stream = GL._RUniformStream(seed)
        draws = [GL._r_poisson!(stream, rate) for rate in view(fixture, :, 1)]
        @test draws == fixture[:, 2]
        after = vec(readdlm(joinpath(out, "cursor-$seed.txt"), Float64))
        @test [GL._r_uniform!(stream) for _ in 1:32] == after
    end
    # Existing uniform and normal callers must see the same Twister output.
    for seed in (0, 104)
        stream = GL._RUniformStream(seed)
        @test [GL._r_uniform!(stream) for _ in 1:625] == GL._coefficient_r_uniforms(seed, 625)
    end
end

@testset "Poisson conditional draws and simulation-rank residuals" begin
    for tag in ("poisson", "poisson-masked")
        masked = endswith(tag, "-masked")
        payload(k) = readdlm(joinpath(fixtures, "$tag-payload-$k.tsv"), '\t', Any)
        responses = String.(vec(payload("labels")))
        raw_units = String.(vec(payload("units")))
        order = sortperm(raw_units)
        units = raw_units[order]
        y = Int.(payload("y"))[:, order]
        mask = masked ? Bool.(payload("mask"))[:, order] : nothing
        fit = if masked
            formula = GL.StatsModels.Term(:value) ~ GL.StatsModels.ConstantTerm(1)
            gllvm(formula, y, (; unit = units); family = GL.Poisson(), K = 1, mask)
        else
            formula = :(responses(r3,r1,r4,r2) ~ 1 + latent(1 | unit, d = 1, unique = false))
            gllvm(formula, (; unit = units, r3 = y[1,:], r1 = y[2,:], r4 = y[3,:], r2 = y[4,:]);
                  family = GL.Poisson(), unit = :unit)
        end
        options = (; y, rule = :gllvmtmb_julia, response_names = responses, unit_names = units, mask)
        rates = predict(fit, y; mask)
        @test minimum(rates) < 10 <= maximum(rates)
        @test rates ≈ readdlm(joinpath(out, "$tag-rates.tsv"), '\t', Float64) atol=1e-9
        oracle = readdlm(joinpath(out, "$tag-draws.tsv"), '\t', Any)
        sims = simulate(fit; options..., nsim = 3, seed = 104)
        draws = Matrix(sims)
        observed = oracle[:, 2:end] .!= "NA"
        @test sims.rownames == oracle[:, 1]
        @test sims.colnames == ("sim_1", "sim_2", "sim_3")
        @test .!ismissing.(draws) == observed
        @test Float64.(draws[observed]) == Float64.(oracle[:, 2:end][observed])
        @test isequal(draws[:, 1], vec(Matrix(simulate(fit; options..., seed = 104))))
        @test isequal(draws, simulate(fit; options..., nsim = 3, seed = 104, format = :matrix))
        @test_throws ArgumentError simulate(fit; options..., condition_on_RE = false)
        @test_throws ArgumentError simulate(fit; options..., newdata = (;))
        @test_throws ArgumentError simulate(fit; options..., seed = 104, rng = Xoshiro(104))
        @test_throws ArgumentError simulate(fit; options..., nsim = 0)

        for scale in (:uniform, :normal)
            report = diagnostic_table(residuals(fit; options..., type = :simulation_rank,
                                                nsim = 3, seed = 104, scale))
            reference = readdlm(joinpath(out, "$tag-rank-$scale.tsv"), '\t', Any)
            @test report.var".row" == Int.(reference[:, 1])
            @test report.trait == reference[:, 2]
            @test report.unit == reference[:, 3]
            @test report.status == reference[:, 4]
            @test report.u ≈ Float64.(reference[:, 5]) atol=1e-12
            @test report.residual ≈ Float64.(reference[:, 6]) atol=1e-12
            selected = diagnostic_table(residuals(fit; options..., type = :simulation_rank,
                response = "r1", ndraws = 3, seed = 104, scale))
            @test isequal(selected, map(v -> v[report.trait .== "r1"], report))
            println(tag, " ", scale, " maximum rank residual difference ",
                    maximum(abs.(report.residual .- Float64.(reference[:, 6]))))
        end
        native = simulate(fit, size(y, 2); rng = Xoshiro(5))
        @test size(native) == size(y)
    end
end
