using DelimitedFiles, GLLVModels, StatsModels, Test

function read_table(root, name)
    data, names = readdlm(joinpath(root, name * ".csv"), ',', Any; header = true)
    return data, Tuple(Symbol.(vec(names)))
end

@testset "Ordinary NB2 missing-response report" begin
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
    @test any(isequal(0), skipmissing(Y))
    @test all(ismissing, Y[:, 23])
    for rank in 0:1, layout in ("wide", "long"), policy in ("include", "drop")
        missing_policy = miss_control(response = policy)
        wide_formula = rank == 0 ? :(responses(a, b, c) ~ 1) :
            :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false))
        fit = if layout == "wide"
            gllvm(wide_formula, wide; family = nbinom2(), unit = :unit, keep_data = true, missing = missing_policy)
        else
            gllvm(@formula(value ~ 1), long; family = nbinom2(), K = rank,
                  response = :response, unit = :unit, keep_data = true, missing = missing_policy)
        end
        expected, columns = read_table(root, "$layout-$rank-$policy")
        metrics, _ = read_table(root, "$layout-$rank-$policy-fit")
        @test fit.fit.converged && metrics[1, 3] == "converged"
        @test nobs(fit) == metrics[1, 2] == 355
        ll = loglikelihood(fit)
        @test ll ≈ metrics[1, 1] atol=2e-6 rtol=0
        @test loglikelihood(fit; format = :report) == (; loglikelihood = ll, df = dof(fit), nobs = 355)
        @test dof(fit) == metrics[1, 4]
        @test dof_residual(fit) == 355 - dof(fit)
        sizes, _ = read_table(root, "$layout-$rank-$policy-sizes")
        @test fit.fit.group == 1:3
        @test fit.fit.r_group ≈ Float64.(sizes[:, 2]) atol=4e-5 rtol=0
        @test coefnames(fit) == ["a", "b", "c"]
        @test coef(fit) == fit.fit.β
        means = fitted(fit)
        @test means == predict(fit)
        @test all(isnan, residuals(fit; type = :pearson)[ismissing.(Y)])
        variance = means .+ means .^ 2 ./ fit.fit.r_group
        observed = .!ismissing.(Y)
        @test residuals(fit; type = :pearson)[observed] ≈
            ((coalesce.(Y, 0) .- means) ./ sqrt.(variance))[observed]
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
        if policy == "include"
            expected_grid, _ = read_table(root, "$layout-$rank-$policy-grid")
            by_key = Dict((Int(row[1]), String(row[2])) => (Float64(row[3]), Float64(row[4]))
                          for row in eachrow(expected_grid))
            link_table = predict(fit; type = :link, format = :r_table)
            response_table = predict(fit; format = :r_table)
            keys_in_table = collect(zip(parse.(Int, response_table.unit), response_table.trait))
            @test length(unique(keys_in_table)) == length(by_key) == 360
            @test all(haskey(by_key, key) for key in keys_in_table)
            @test response_table.trait == link_table.trait && response_table.unit == link_table.unit
            matched = [by_key[key] for key in keys_in_table]
            link_gap = maximum(abs, link_table.est .- first.(matched))
            count_gap = maximum(abs, response_table.est .- last.(matched))
            @test link_gap < 6e-6
            @test count_gap < 6e-6
            @info "NB2 grid comparison" rank layout link_gap count_gap
            @test Matrix(fitted(fit; format = :r_matrix)) == means
            @test_throws ArgumentError predict(fit; newdata = wide)
        end
        @test length(mu.est) == (policy == "include" ? 5 : 0)
        @test !(22 in mu.unit)
        @test_throws ArgumentError predict_missing(fit; se = true)
        @test_throws ArgumentError predict_missing(fit; se = true, se_route = "boot")
        @test predict_missing(fit; format = :r_table, se_route = :sim, n_sim = 10) == eta
        @test_throws ArgumentError predict_missing(fit; type = :bad)
        @test_throws ArgumentError predict_missing(fit; format = :bad)
        @info "Ordinary NB2 report comparison" rank layout policy loglik_gap=abs(ll - metrics[1, 1]) max_prediction_gap=maximum(abs, mu.est .- Float64.(expected[:, 6]); init=0.0)
    end
    wide_formula = :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false))
    policy = miss_control(response = "include")
    legacy = gllvm(wide_formula, wide; family = nbinom2(), unit = :unit, missing = policy)
    retain = gllvm(wide_formula, wide; family = nbinom2(), unit = :unit, missing = policy, keep_data = true)
    @test legacy isa NBGroupedFit
    @test coef(legacy) == coef(retain)
    @test loglikelihood(legacy) == loglikelihood(retain)
    @test legacy.r_group == retain.fit.r_group

    shared = gllvm(wide_formula, wide; family = nbinom2(), unit = :unit, missing = policy,
                   disp_group = nothing, keep_data = true)
    explicit = fit_nb_gllvm_grouped(Y; K = 1, group = ones(Int, 3))
    @test length(shared.fit.r_group) == 1
    @test shared.fit.r_group == explicit.r_group
    @test loglikelihood(shared) == loglikelihood(explicit)
    @test length(predict_missing(shared).est) == 5
    shared_long = gllvm(@formula(value ~ 1), long; family = nbinom2(), K = 1,
                        response = :response, unit = :unit, missing = policy,
                        disp_group = nothing, keep_data = true)
    @test coef(shared_long) == coef(shared)
    @test loglikelihood(shared_long) == loglikelihood(shared)
    @test_throws ArgumentError gllvm(wide_formula, wide; family = nbinom2(), unit = :unit,
        missing = miss_control(predictor = "model"), keep_data = true)
end
