using GLLVModels, DelimitedFiles, Random, Test
const out = only(ARGS)
const seed = 928
const labels = ["a", "b", "c"]
const fixtures = joinpath(@__DIR__, "..", "..", "test", "fixtures")
read_oracle(name) = readdlm(joinpath(out, name * ".tsv"), '\t', Any; header=true)

function shared_fit(name, prefix, N)
    r, _ = read_oracle(prefix * "-parameters")
    phi = name == "zi_nbinom2" ? Float64.(r[:, 5]) : Float64[]
    return GLLVModels.ZiFit(Symbol(name), Float64.(r[:, 1]), reshape(Float64.(r[:, 2]), :, 1),
                           Float64.(r[:, 3]), Float64.(r[:, 4]), phi, N, NaN, true, 0, NaN)
end

function check_rank(name, report)
    r, header = read_oracle(name)
    data = diagnostic_table(report)
    @test collect(keys(data)) == Symbol.(vec(header))
    for column in (1:7..., 12:16...)
        @test data[column] == r[:, column]
    end
    @test all(ismissing, data.cdf_lower) && all(ismissing, data.cdf_upper)
    @test maximum(abs, data.u - Float64.(r[:, 10])) < 2e-14
    @test maximum(abs, data.residual - Float64.(r[:, 11])) < 2e-14
    @test Int.(data.condition_on_RE) == Int.(r[:, 17] .== "TRUE")
    return data
end

function check_fit(name, prefix, fit, y; row_order=nothing, unit_order=nothing)
    base = (; rule=:gllvmtmb, y, seed, row_order, unit_order)
    for condition_on_RE in (true, false)
        mode = condition_on_RE ? "conditional" : "marginal"
        expected, _ = read_oracle(prefix * "-" * mode)
        actual = simulate(fit; base..., nsim=3, condition_on_RE)
        @test actual == Int.(expected)
        @test simulate(fit; base..., condition_on_RE) == actual[:, 1:1]
        Random.seed!(85)
        first = rand()
        Random.seed!(85)
        simulate(fit; base..., condition_on_RE)
        @test rand() == first
        if !condition_on_RE
            @test simulate(fit; base..., nsim=3) == actual
        end
        for (response, subset) in ((nothing, "all"), ("b", "selected")), scale in (:normal, :uniform)
            ref = join((prefix, mode, subset, string(scale)), "-")
            report = residuals(fit; base..., response_names=labels, type=:simulation_rank,
                               condition_on_RE, ndraws=3, response, scale)
            check_rank(ref, report)
        end
    end
end

@testset "Pinned R zero-inflated simulation and ranks" begin
    for name in ("zi_poisson", "zi_nbinom2", "zi_binomial")
        raw, _ = readdlm(joinpath(fixtures, name * "_p1_data.csv"), ',', Int; header=true)
        p, n = maximum(raw[:, 2]), maximum(raw[:, 1])
        Y = permutedims(reshape(raw[:, 3], n, p))
        N = size(raw, 2) == 4 ? permutedims(reshape(raw[:, 4], n, p)) : nothing
        fit = shared_fit(name, name, N)
        check_fit(name, name, fit, Y)
        if N === nothing && name == "zi_poisson"
            wide = (; unit=1:n, a=Y[1, :], b=Y[2, :], c=Y[3, :])
            fitted_model = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | unit, d=1, unique=false)),
                                 wide; unit=:unit, family=zi_poisson())
            @test fitted_model.converged
            @test simulate(fitted_model; seed, nsim=2) == simulate(fitted_model; y=Y, seed, nsim=2)
            report = residuals(fitted_model; seed, type=:simulation_rank, response="b", nsim=3)
            @test diagnostic_table(report).trait == fill("b", n)
        end
        @test size(simulate(fit, n; rng=Xoshiro(seed))) == size(Y)
        @test_throws ArgumentError simulate(fit)
        @test_throws ArgumentError simulate(fit; y=Y, nsim=false)
        @test_throws ArgumentError simulate(fit; y=Y, seed=Inf)
        @test_throws ArgumentError simulate(fit; y=Y, seed=seed, unit_order=fill(1, n))
        @test_throws ArgumentError simulate(fit; y=Y, newdata=(; unit=[1], response=["b"]))
        @test_throws ArgumentError residuals(fit; y=Y, type=:simulation_rank, nsim=2, ndraws=3)
        report = residuals(fit; y=Y, type=:simulation_rank, seed)
        data = diagnostic_table(report)
        @test all(==(50), data.nsim)
        @test all(data.condition_on_RE)

        if N === nothing
            continue
        end
        prefix = "zi_binomial-reordered-zero"
        counts, trials = copy(Y), copy(N)
        counts[:, 1] .= trials[:, 1] .= 0
        counts[1, 5] = trials[1, 5] = 0
        zero_fit = shared_fit(name, prefix, trials)
        rows, _ = read_oracle(prefix * "-rows")
        sites, _ = read_oracle(prefix * "-sites")
        unit_order = Int.(sites[:, 2])
        @test unit_order != sort(unit_order)
        @test 1 in unit_order && !(1 in rows[:, 1])
        grid = LinearIndices(counts)
        observed_cells = [grid[findfirst(==(label), labels), Int(unit)] for (unit, label) in eachrow(rows[:, 1:2])]
        @test length(observed_cells) == length(counts) - 4
        @test Int.(counts[observed_cells]) == Int.(rows[:, 3])
        row_order = vcat(observed_cells, findall(iszero, vec(trials)))
        @test isperm(row_order)
        @test isperm(unit_order)
        check_fit(name, prefix, zero_fit, counts; row_order, unit_order)
    end
end
