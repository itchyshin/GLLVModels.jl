module ResponseCoefficientSimulationOracle

using DelimitedFiles, GLLVModels, Random, Test

out = only(ARGS)
read_table(name, type = Any) = readdlm(joinpath(out, name * ".csv"), ',', type; header = true)
value(x) = x isa Real ? Float64(x) : missing
K, headings = read_table("kernel", Float64)
labels = String.(vec(headings))
raw, _ = read_table("varied-basis-missing-training")
training = (; unit = Int.(raw[:, 1]), response = String.(raw[:, 2]),
             x_var = Float64.(raw[:, 7]), value = value.(raw[:, 5]))
newrows, _ = read_table("coef-predict-newdata")
grid = (; unit = Int.(newrows[:, 1]), response = String.(newrows[:, 2]),
         x_var = value.(newrows[:, 3]))

function check_draws(actual, name)
    raw, _ = read_table("coef-sim-public-$name")
    expected = value.(raw)
    @test size(actual) == size(expected)
    @test ismissing.(actual) == ismissing.(expected)
    @test all(isapprox(a, b; atol = 2e-6, rtol = 0) for (a, b) in zip(skipmissing(actual), skipmissing(expected)))
end

function check_ranks(rows, name)
    expected, heading = read_table("coef-sim-public-$name")
    @test string.(collect(keys(rows))) == vec(heading)
    @test size(expected, 1) == length(rows.status)
    for (j, key) in enumerate(keys(rows))
        actual = rows[key]
        target = expected[:, j]
        if key in (:cdf_lower, :cdf_upper, :u, :residual)
            absent = target .== "NA"
            @test ismissing.(actual) == absent
            @test all(isapprox(a, b; atol = 1e-11, rtol = 0) for
                (a, b) in zip(skipmissing(actual), Float64.(target[.!absent])))
        elseif key == :condition_on_RE
            @test actual == (target .== "TRUE")
        else
            @test actual == target
        end
    end
end

@testset "Pinned Gaussian response coefficient simulation and rank diagnostics" begin
    for kind in ("iid", "kernel", "slope")
        if kind == "iid"
            formula = :(value ~ 1 + x_var + column_coef(1 + x_var | response))
            options = (;)
        else
            marker = kind == "kernel" ? :(kernel_coef(1 + x_var | response, K = K, rho = 0.58)) :
                                        :(kernel_slope(x_var | response, K = K))
            formula = :(value ~ 1 + x_var + $marker)
            options = (; kernel_env = (; K), kernel_labels = labels)
        end
        for policy in ("drop", "include")
            key = "$kind-$policy"
            seed = policy == "drop" ? -41 : 914
            fit = gllvm(formula, training; options..., missing = miss_control(response = policy))
            conditional = @test_logs simulate(fit; nsim = 4, seed, condition_on_RE = true)
            fallback = @test_logs (:warn, r"falls back to fitted") simulate(fit, 4; seed)
            fresh = @test_logs (:warn, r"Fresh predictions omit") simulate(fit; nsim = 4, seed, newdata = grid)
            @test isequal(conditional, fallback)
            @test isequal(simulate(fit; seed, condition_on_RE = true)[:, 1], conditional[:, 1])
            @test isequal(simulate(fit; nsim = 2, seed, condition_on_RE = true), conditional[:, 1:2])
            check_draws(conditional, "$key-conditional")
            check_draws(fresh, "$key-fresh")
            @test_throws ArgumentError simulate(fit; seed, n = 2)
            @test_throws ArgumentError simulate(fit; seed, rng = MersenneTwister(9))
            @test_throws ArgumentError simulate(fit, 2; nsim = 2)
            @test_throws ArgumentError simulate(fit; seed, nsim = 0)
            normal = diagnostic_table(residuals(fit; type = :simulation_rank, nsim = 4, seed))
            check_ranks(normal, "$key-ranks")
            subset = diagnostic_table(residuals(fit; type = :simulation_rank, ndraws = 4, seed,
                         response = ["r01", "r02"], scale = :uniform))
            check_ranks(subset, "$key-selected")
            default_rank = @test_logs (:warn, r"falls back to fitted") residuals(fit;
                type = :simulation_rank, nsim = 4, seed, condition_on_RE = false)
            default_rows = diagnostic_table(default_rank)
            @test isequal(default_rows.residual, normal.residual)
            @test !any(default_rows.condition_on_RE)
            if key == "kernel-include"
                plot = predictive_check(fit; type = :rq_qq, residual_type = :simulation_rank,
                                        response = ["r01", "r02"], nsim = 4, seed)
                check_ranks(diagnostic_table(plot), "$key-qq")
                svg = sprint(show, MIME"image/svg+xml"(), plot)
                @test occursin("Missing responses omitted: 2", svg)
                @test count("<circle", svg) == 30
                write(joinpath(out, "coef-simulation-rank-julia.svg"), svg)
            end
        end
    end
end

@testset "Pinned wide Gaussian response coefficient simulation" begin
    vals, names = read_table("varied-wide-missing")
    columns = Tuple(j == 1 ? Int.(vals[:, j]) : value.(vals[:, j]) for j in axes(vals, 2))
    wide = NamedTuple{Tuple(Symbol.(vec(names)))}(columns)
    meta = first(readdlm(joinpath(out, "wide-reference-interleaved", "metadata.csv"), ',', String; header = true))
    column_data = (; response = meta[:, 1], pathway = meta[:, 2])
    lhs = Expr(:call, :responses, Symbol.(labels)...)
    formula = :($lhs ~ 0 + pathway + pathway & x + kernel_coef(1 + x | response, K = K, rho = 0.58))
    for policy in ("drop", "include")
        fit = gllvm(formula, wide; column_data, missing = miss_control(response = policy),
                    kernel_env = (; K), kernel_labels = labels)
        check_draws(simulate(fit; nsim = 4, seed = 914, condition_on_RE = true), "wide-$policy")
        check_ranks(diagnostic_table(residuals(fit; type = :simulation_rank, nsim = 4, seed = 914)),
                    "wide-$policy-ranks")
    end
end

end
