using DelimitedFiles, GLLVModels, Random, Test

function fixture(masked)
    rng = MersenneTwister(48297)
    p, n = 4, 100
    latent_values = [0.65, 0.55, -0.45, 0.32] * randn(rng, n)'
    y = latent_values .+ 0.38 * randn(rng, p, n)
    responses = ["r3", "r1", "r4", "r2"]
    unit = ["u" * lpad(i, 3, '0') for i in 1:n]
    if masked
        y = Matrix{Union{Missing, Float64}}(y)
        y[3, 2] = missing
        y[:, 9] .= missing
    end
    formula = :(responses(r3, r1, r4, r2) ~ 1 + latent(1 | unit, d = 1, unique = false))
    data = (; unit, r3 = y[1, :], r1 = y[2, :], r4 = y[3, :], r2 = y[4, :])
    return gllvm(formula, data; unit = :unit), y, responses, unit
end

function emit(out)
    for (tag, masked) in (("complete", false), ("masked", true))
        fit, y, responses, units = fixture(masked)
        @assert fit.fit.converged
        for (name, value) in (
            ("y", coalesce.(y, "NA")),
            ("loadings", getLoadings(fit.fit; rotate = false)),
            ("scores", getLV(fit.fit, y; X = fit.design, rotate = false)),
            ("alpha", coef(fit)), ("sigma", [fit.fit.pars.σ_eps]),
            ("responses", responses), ("units", units),
        )
            writedlm(joinpath(out, "$tag-$name.tsv"), value, '\t')
        end
    end
end

function verify(out)
    @testset "Gaussian simulation and rank residuals versus the R Julia engine" begin
        for (tag, masked) in (("complete", false), ("masked", true))
            fit, y, responses, units = fixture(masked)
            read_file(name) = readdlm(joinpath(out, "$tag-$name.tsv"), '\t', Any)
            reference = read_file("r-simulation")
            labels = vec([response * ":" * unit for response in responses, unit in units])
            native_rng = Xoshiro(2026)
            native = simulate(fit; nsim = 3, rng = copy(native_rng))
            @test size(native) == (4, 100, 3)
            @test isequal(native, simulate(fit; nsim = 3,
                                           condition_on_RE = false, rng = copy(native_rng)))
            @test ismissing.(native[:, :, 1]) == ismissing.(y)
            sims = simulate(fit; rule = :gllvmtmb_julia, nsim = 3, seed = 104)
            draws = Matrix(sims)
            observed = reference[:, 2:end] .!= "NA"
            @test sims.rownames == reference[:, 1] == labels
            @test sims.colnames == ("sim_1", "sim_2", "sim_3")
            @test .!ismissing.(draws) == observed
            max_draw_delta = maximum(abs.(Float64.(draws[observed]) .-
                                          Float64.(reference[:, 2:end][observed])))
            @test max_draw_delta < 1e-9
            @test isequal(sims[:, 1:1], simulate(fit; rule = :gllvmtmb_julia, seed = 104))
            @test isequal(draws, simulate(fit; rule = :gllvmtmb_julia, nsim = 3,
                                          seed = 104, format = :matrix))
            @test_throws ArgumentError simulate(fit; rule = :gllvmtmb_julia, condition_on_RE = false)
            @test_throws ArgumentError simulate(fit; rule = :gllvmtmb_julia, newdata = (;))
            @test_throws ArgumentError simulate(fit; rule = :gllvmtmb_julia, seed = 2, rng = native_rng)
            @test_throws ArgumentError simulate(fit; rule = :gllvmtmb_julia, nsim = 0)

            for scale in (:uniform, :normal)
                ours = diagnostic_table(residuals(fit; rule = :gllvmtmb_julia,
                    type = :simulation_rank, nsim = 3, seed = 104, scale))
                expected = read_file("r-rank-$scale")
                @test ours.var".row" == Int.(expected[:, 1]) == findall(.!ismissing.(vec(y)))
                @test ours.trait == expected[:, 2]
                @test ours.unit == expected[:, 3]
                @test ours.status == expected[:, 4]
                @test ours.u ≈ Float64.(expected[:, 5]) atol=1e-12
                @test ours.residual ≈ Float64.(expected[:, 6]) atol=1e-12
                selected = diagnostic_table(residuals(fit; rule = :gllvmtmb_julia,
                    type = :simulation_rank, ndraws = 3, seed = 104, scale, response = "r1"))
                @test isequal(selected, map(v -> v[ours.trait .== "r1"], ours))
                println(tag, " ", scale, " maximum simulation difference ", max_draw_delta,
                        ", rank difference ", maximum(abs.(ours.residual .- Float64.(expected[:, 6]))))
            end
        end
    end
end

mode, out = ARGS
mode == "emit" ? emit(out) : verify(out)
