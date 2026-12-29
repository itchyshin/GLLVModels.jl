using DelimitedFiles, GLLVModels, StatsModels, Test
using Distributions: Poisson, logpdf

function read_table(root, name)
    data, names = readdlm(joinpath(root, name * ".csv"), ',', Any; header = true)
    return data, Tuple(Symbol.(vec(names)))
end

@testset "Ordinary Poisson missing-response report" begin
    root = only(ARGS)
    wide_raw, _ = read_table(root, "wide")
    long_raw, _ = read_table(root, "long")
    count_or_missing(x) = x == "NA" ? missing : Int(x)
    wide = (unit = Int.(wide_raw[:, 1]), a = count_or_missing.(wide_raw[:, 2]),
            b = count_or_missing.(wide_raw[:, 3]), c = count_or_missing.(wide_raw[:, 4]))
    long = (unit = Int.(long_raw[:, 1]), response = String.(long_raw[:, 2]),
            value = count_or_missing.(long_raw[:, 3]))
    Y = stack((wide.a, wide.b, wide.c); dims = 1)
    @test count(!ismissing, Y) == 355
    @test count(x -> isequal(x, 0), Y) == 82
    @test all(ismissing, Y[:, 23])
    for rank in 0:1, layout in ("wide", "long"), policy in ("include", "drop")
        missing_policy = miss_control(response = policy)
        wide_formula = rank == 0 ? :(responses(a, b, c) ~ 1) :
            :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false))
        fit = if layout == "wide"
            gllvm(wide_formula, wide; family = Poisson(), unit = :unit, missing = missing_policy)
        else
            gllvm(@formula(value ~ 1), long; family = Poisson(), K = rank,
                  response = :response, unit = :unit, keep_data = true, missing = missing_policy)
        end
        expected, columns = read_table(root, "$layout-$rank-$policy")
        metrics, _ = read_table(root, "$layout-$rank-$policy-fit")
        @test fit.fit.converged && metrics[1, 3] == "converged"
        @test nobs(fit) == metrics[1, 2] == 355
        ll = loglikelihood(fit)
        @test ll ≈ metrics[1, 1] atol=2e-6 rtol=0
        @test loglikelihood(fit; format = :report) == (; loglikelihood = ll, df = dof(fit), nobs = 355)
        @test dof_residual(fit) == 355 - dof(fit)
        @test coefnames(fit) == ["a", "b", "c"]
        @test coef(fit) == fit.fit.β
        @test fitted(fit) == predict(fit)
        eta = predict_missing(fit; format = :r_table)
        mu = predict_missing(fit; type = :response)
        response = layout == "wide" ? eta.trait : eta.response
        @test keys(eta) == columns[1:5]
        @test eta.original_row == Int.(expected[:, 1])
        @test eta.model_row == Int.(expected[:, 2])
        @test eta.unit == Int.(expected[:, 3])
        @test string.(response) == String.(expected[:, 4])
        @test eta.est ≈ Float64.(expected[:, 5]) atol=3e-6 rtol=0
        @test mu.est ≈ Float64.(expected[:, 6]) atol=3e-6 rtol=0
        @test mu.est ≈ exp.(eta.est) atol=1e-13 rtol=0
        @test mu.response == response
        @test length(mu.est) == (policy == "include" ? 5 : 0)
        @test !(22 in mu.unit)
        @test_throws ArgumentError predict_missing(fit; se = true)
        @test_throws ArgumentError predict_missing(fit; se = true, se_route = "boot")
        @test predict_missing(fit; format = :r_table, se_route = :sim, n_sim = 10) == eta
        @test_throws ArgumentError predict_missing(fit; type = :bad)
        @test_throws ArgumentError predict_missing(fit; format = :bad)
        if rank == 0
            independent_means = [sum(skipmissing(row)) / count(!ismissing, row) for row in eachrow(Y)]
            exact_loglik = sum(sum(logpdf.(Poisson(mean), skipmissing(row)))
                               for (mean, row) in zip(independent_means, eachrow(Y)))
            # The default fitter stops at a score tolerance of 1e-5.
            score = [sum(skipmissing(row)) - count(!ismissing, row) * mean
                     for (mean, row) in zip(exp.(coef(fit)), eachrow(Y))]
            @test maximum(abs, score) < 1e-5
            @test ll ≈ exact_loglik atol=1e-10 rtol=0
        end
        @info "Ordinary Poisson report comparison" rank layout policy loglik_gap=abs(ll - metrics[1, 1]) max_prediction_gap=maximum(abs, mu.est .- Float64.(expected[:, 6]); init=0.0)
    end
    complete_wide = (unit = wide.unit, a = coalesce.(wide.a, 0),
                     b = coalesce.(wide.b, 0), c = coalesce.(wide.c, 0))
    ordinary_formula = :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false))
    ordinary = gllvm(ordinary_formula, complete_wide; family = Poisson(), unit = :unit)
    legacy = gllvm(:(traits(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false)),
                   complete_wide; family = Poisson(), unit = :unit)
    @test ordinary isa GLLVModels.PoissonFit
    @test coef(ordinary) == coef(legacy)
    complete_long = (species = long.response, site = long.unit, value = coalesce.(long.value, 0))
    @test gllvm(@formula(value ~ 1), complete_long; family = Poisson(), K = 0) isa GLLVModels.PoissonFit
end
