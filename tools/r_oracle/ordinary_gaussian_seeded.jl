using DelimitedFiles, GLLVModels, LinearAlgebra, Random, Test

const GL = GLLVModels
input, oracle = ARGS
data = reverse(readdlm(input, ',', Float64; skipstart=1); dims=1)
id = Int.(data[:, 1])
y = Matrix{Union{Missing,Float64}}(data[:, 2:4])
y[id .== 4, :] .= missing
y[id .== 7, 2] .= missing
wide = (; id, a=y[:, 1], b=y[:, 2], c=y[:, 3])
long = (; id=reverse(repeat(id; inner=3)), response=reverse(repeat(["a", "b", "c"]; outer=length(id))),
         y=reverse(vec(permutedims(y))))
factor_levels = vcat(2:2:60, 1:2:60)

function report_table(path)
    values, header = readdlm(path, '\t', Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(values))))
end

@testset "Pinned ordinary Gaussian seeded simulation and ranks" begin
    for layout in ("wide", "long"), policy in ("include", "drop"), rank in 0:1
        prefix = join((layout, policy, rank), "-")
        reference = report_table(joinpath(oracle, prefix * ".rows"))
        options = (; unit=:id, missing=miss_control(response=policy))
        fit = if layout == "wide"
            formula = rank == 0 ? :(responses(a, b, c) ~ 1) :
                :(responses(a, b, c) ~ 1 + latent(1 | id, d=1, unique=false))
            gllvm(formula, wide; options...)
        else
            gllvm(@formula(y ~ 1), long; response=:response, K=rank, keep_data=true, options...)
        end
        @test nobs(fit) == 176
        state = GL._ordinary_gaussian_draw_data(fit)
        rows = CartesianIndices(state.Y)[state.cells]
        @test reference.unit == [state.units[i[2]] for i in rows]
        @test reference.response == [state.labels[i[1]] for i in rows]
        mask = [x === true || x == "TRUE" for x in reference.measured]
        @test state.mask[state.cells] == mask
        @test isapprox(state.fit.pars.σ_eps, reference.sigma[1]; atol=2e-5, rtol=0)
        grid = (; id=[7, 999, 7, missing], response=["b", "a", "b", "c"])
        fresh = simulate(fit; nsim=5, seed=173, newdata=grid, rule=:gllvmtmb)
        @test fresh == simulate(fit; nsim=5, seed=173, newdata=grid, rule=:gllvmtmb,
                                 condition_on_RE=true)
        reference_fresh = readdlm(joinpath(oracle, prefix * ".fresh"), '\t', Float64)
        @test maximum(abs, fresh .- reference_fresh) < 8e-5
        for conditional in (true, false)
            settings = if !conditional && rank == 1
                target = [reference.loading[findfirst(==(label), reference.response)] for label in state.labels]
                align = sign(dot(state.fit.pars.Λ[:, 1], target))
                (; level_order=factor_levels, loading_signs=[align])
            else
                NamedTuple()
            end
            tag = conditional ? "conditional" : "marginal"
            stem = joinpath(oracle, prefix * "." * tag)
            reference_draws = readdlm(stem * ".tsv", '\t', Any)
            Random.seed!(117)
            caller_next = rand()
            Random.seed!(117)
            drawn = simulate(fit; nsim=5, rule=:gllvmtmb, seed=173,
                             condition_on_RE=conditional, settings...)
            @test rand() == caller_next
            @test size(drawn) == size(reference_draws)
            @test ismissing.(drawn) == (reference_draws .== "NA")
            valid = .!ismissing.(drawn)
            error = maximum(abs, drawn[valid] .- reference_draws[valid])
            @info "Paired ordinary Gaussian simulation error" prefix tag error
            @test error < 8e-5
            ranks = diagnostic_table(residuals(fit; type=:simulation_rank, response=["a","c"],
                     nsim=5, seed=173, condition_on_RE=conditional, settings...))
            expected_ranks = report_table(stem * ".rank")
            @test ranks.var".row" == expected_ranks.var".row"
            @test ranks.trait == expected_ranks.trait
            @test ranks.status == expected_ranks.status
            ok = ranks.status .== "ok"
            @test ismissing.(ranks.u) == .!ok
            @test maximum(abs, ranks.u[ok] .- expected_ranks.u[ok]) < 1e-14
            @test maximum(abs, ranks.residual[ok] .- expected_ranks.residual[ok]) < 1e-12
            plotted = predictive_check(fit; residual_type=:simulation_rank, response=["a","c"],
                        nsim=5, seed=173, condition_on_RE=conditional, settings...)
            @test isequal(diagnostic_table(plotted), ranks)
        end
    end
end
