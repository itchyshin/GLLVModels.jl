using DelimitedFiles, GLLVModels, LinearAlgebra, Test
using Distributions: Binomial, Gamma, Poisson
using StatsModels: nobs

function read_csv(path)
    data, header = readdlm(path, ',', Any; header = true)
    return data, Tuple(Symbol.(vec(header)))
end

function input_table(path, measurement)
    values, keys = read_csv(path)
    columns = map(enumerate(keys)) do (j, key)
        key in (:trait, :response) && return string.(values[:, j])
        kind = key === :unit ? Int : measurement
        return [v == "NA" ? missing : kind(v) for v in values[:, j]]
    end
    return NamedTuple{keys}(Tuple(columns))
end

function retained_fit(tag, layout, policy, file; rank = 1)
    family = tag == "gamma" ? Gamma() : tag == "nb1" ? nbinom1() :
        tag == "nb2" ? nbinom2() : tag == "poisson" ? Poisson() : Binomial()
    data = input_table(file, tag == "gamma" ? Float64 : Int)
    options = (; family, unit = :unit, keep_data = true, missing = miss_control(response = policy))
    tag == "gamma" && (options = merge(options, (; disp_group = :response)))
    if layout == "wide"
        lhs = tag == "grouped-binomial" ?
            :(responses(c = cbind(c, cf), b = cbind(b, bf), a = cbind(a, af))) : :(responses(c, b, a))
        rhs = rank == 0 ? 1 : :(1 + latent(1 | unit, d = 1, unique = false))
        return gllvm(Expr(:call, :~, lhs, rhs), data; options...)
    end
    if tag == "nb2"
        data = (; data.unit, response = data.trait, data.value)
        options = merge(options, (; g_tol = 1e-7, iterations = 800))
    end
    formula = tag == "grouped-binomial" ? :(cbind(value, failure) ~ 1) :
        tag == "poisson" ? @formula(count ~ 1) : @formula(value ~ 1)
    return gllvm(formula, data; response = :response, K = rank, options...)
end

function check_case(fit, root, prefix; rank = 1)
    fixture(kind) = read_csv(joinpath(root, "$prefix-$kind.csv"))
    metrics, _ = fixture("fit")
    scores, axes_header = fixture("scores")
    loadings, loading_header = fixture("loadings")
    expected_scores = Float64.(scores[:, 2:end])
    expected_loadings = Float64.(loadings[:, 2:end])
    axes_names = Tuple("LV$j" for j in 1:rank)
    @test axes_header == (:unit, Symbol.(axes_names)...)
    @test loading_header == (:response, Symbol.(axes_names)...)
    @test fit.fit.converged && metrics[1, 3] == "converged"
    @test nobs(fit) == metrics[1, 2]
    @test loglikelihood(fit) ≈ metrics[1, 1] atol=3e-6 rtol=0
    ord = extract_ordination(fit)
    @test ord.row_id == ord.scores.rownames == string.(scores[:, 1])
    @test ord.loadings.rownames == string.(loadings[:, 1])
    @test ord.scores.colnames == ord.loadings.colnames == axes_names
    @test size(ord.scores) == (metrics[1, 4], rank)
    @test getLV(fit) == ord.scores
    @test getLoadings(fit) == extract_loadings(fit) == ord.loadings
    @test extract_latent_scores(fit) == Matrix(ord.scores)
    @test extract_latent_scores(fit; format = :matrix) == ord.scores
    @test getLoadings(fit; format = :native) isa Matrix
    if rank == 1
        signs = [sign(dot(Matrix(ord.loadings), expected_loadings))]
        @test Matrix(getLV(fit; loading_signs = signs)) ≈ expected_scores atol=3e-5 rtol=0
        @test Matrix(getLoadings(fit; loading_signs = signs)) ≈ expected_loadings atol=3e-5 rtol=0
    end
    contribution = Matrix(ord.scores) * Matrix(ord.loadings)'
    point_gap = maximum(abs, contribution - expected_scores * expected_loadings')
    @test point_gap < 5e-5
    @test Matrix(ord.loadings) * Matrix(ord.loadings)' ≈ expected_loadings * expected_loadings' atol=5e-5 rtol=0
    for method in (:varimax, :promax)
        rs, _ = fixture("$method-scores")
        rl, _ = fixture("$method-loadings")
        julia_s = getLV(fit; rotate = method)
        julia_l = getLoadings(fit; rotate = method)
        @test julia_s.rownames == string.(rs[:, 1])
        @test julia_l.rownames == string.(rl[:, 1])
        @test Matrix(julia_s) * Matrix(julia_l)' ≈ contribution atol=1e-12 rtol=0
        r_scores = Float64.(rs[:, 2:end])
        r_loadings = Float64.(rl[:, 2:end])
        @test maximum(abs, contribution - r_scores * r_loadings') < 5e-5
        score_gap = maximum(abs, Matrix(julia_s) - r_scores)
        loading_gap = maximum(abs, Matrix(julia_l) - r_loadings)
        @test score_gap < 3e-5
        @test loading_gap < 3e-5
        if rank == 2
            fixed = GLLVModels._replicated_rotation(
                (; Λ = expected_loadings, score = expected_scores), String(method))
            fixed_score_gap = maximum(abs, fixed.scores - r_scores)
            fixed_loading_gap = maximum(abs, fixed.Lambda - r_loadings)
            @test fixed_score_gap < 3e-6
            @test fixed_loading_gap < 1e-6
            @info "Rank-two rotation" method point_gap score_gap loading_gap fixed_score_gap fixed_loading_gap
        end
    end
    mean_scores, _ = fixture("mean-scores")
    @test Matrix(extract_ordination(fit; component = "mean").scores) == mean_scores[:, 2:end]
    @test extract_ordination(fit; component = :innovation).scores == ord.scores
    @test getLV(fit; level = :unit_obs, se = true) === nothing
    @test getLoadings(fit; level = :unit_obs) === nothing
    @test extract_ordination(fit; level = :unit_obs) === nothing
    wald = getLV(fit; se = true)
    r_se, se_header = fixture("se")
    @test se_header == axes_header
    @test wald.scores == ord.scores
    @test wald.se.rownames == string.(r_se[:, 1])
    @test wald.se.colnames == axes_names
    se_gap = maximum(abs, Matrix(wald.se) - Float64.(r_se[:, 2:end]))
    @test se_gap < (rank == 1 ? 2e-5 : 8e-5)
    @info "Retained marginal score standard errors" prefix se_gap
    @test_throws ArgumentError getLV(fit; se = true, rotate = :varimax, level = :unit_obs)
    @test_throws ArgumentError getLV(fit; level = :unknown)
    @test_throws ArgumentError getLV(fit; rotate = :unknown)
    @test_throws ArgumentError getLV(fit; level_order = fill(first(ord.row_id), length(ord.row_id)))
    @test_throws ArgumentError getLoadings(fit; loading_signs = fill(true, rank))
    @test_throws ArgumentError getLoadings(fit; format = :unknown)
    @test_throws ArgumentError extract_ordination(fit; component = :unknown)
    reverse_scores = getLV(fit; level_order = reverse(ord.row_id), format = :native)
    @test reverse_scores == reverse(Matrix(ord.scores); dims = 1)
    if rank == 1
        empty_unit = findfirst(==("23"), ord.row_id)
        @test (empty_unit === nothing) == endswith(prefix, "wide-drop")
        if empty_unit !== nothing
            @test iszero(ord.scores[empty_unit, 1])
            @test wald.se[empty_unit, 1] == 1
        end
    else
        @test maximum(abs, getLV(fit; rotate = :varimax) - getLV(fit; rotate = :promax)) > 1e-4
    end
end

root, scalar, poisson, binomial, rank_two = ARGS
@testset "Retained latent point scores and loadings" begin
    for (tag, inputs) in (("nb1", scalar), ("gamma", scalar), ("poisson", poisson),
                          ("grouped-binomial", binomial)),
        layout in ("wide", "long"), policy in ("include", "drop")

        file = tag in ("nb1", "gamma") ? "$tag-$layout-input.csv" : "$layout.csv"
        prefix = "$tag-$layout-$policy"
        @testset "$prefix" begin
            fit = retained_fit(tag, layout, policy, joinpath(inputs, file))
            check_case(fit, root, prefix)
        end
    end
    rank_zero = retained_fit("nb1", "wide", "include", joinpath(scalar, "nb1-wide-input.csv"); rank = 0)
    @test getLV(rank_zero; se = true) === nothing
    @test getLoadings(rank_zero) === nothing
    @test extract_ordination(rank_zero) === nothing
    @test extract_latent_scores(rank_zero) === nothing
    @testset "nb2 rank two" begin
        fit = retained_fit("nb2", "long", "include", rank_two; rank = 2)
        check_case(fit, root, "nb2-rank-two-long-include"; rank = 2)
    end
    boundary = retained_fit("nb2", "wide", "include", joinpath(scalar, "nb2-wide-input.csv"))
    @test any(boundary.fit.dispersion_boundary)
    Y, options = GLLVModels._retained_response_data(boundary.fit, boundary.responses, boundary.trials)
    H = GLLVModels._family_hessian(GLLVModels._family_ci(boundary.fit, Y; options...))
    available = all(isfinite, H) && isposdef(Symmetric(H))
    wald = if available
        getLV(boundary; se = true)
    else
        @test_logs (:warn, r"Marginal score standard errors are unavailable") getLV(boundary; se = true)
    end
    @test available ? all(isfinite, wald.se) : all(isnan, wald.se)
    @test wald.scores == getLV(boundary)
    @info "NB2 boundary marginal score information" positive_definite=available
end
