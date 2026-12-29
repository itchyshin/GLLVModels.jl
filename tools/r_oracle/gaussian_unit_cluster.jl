# Compare a joint unit and cluster model against the pinned R result.
using DelimitedFiles, GLLVModels, Test

out = only(ARGS)
data, header = readdlm(joinpath(out, "measurements.csv"), ',', Any; header = true)
has_cluster2 = "cluster2" in header
expected = ["unit", "response", "cluster", "value"]
has_cluster2 && push!(expected, "cluster2")
@assert vec(header) == expected
table = (unit = Int.(data[:, 1]), response = String.(data[:, 2]), value = Float64.(data[:, 4]))
labels = sort(unique(table.response))
units = sort(unique(table.unit))
p, n = length(labels), length(units)
clusters = vec(reshape(Int.(data[:, 3]), p, n)[1, :])
terms = [GroupingTerm(:unit; mode = :latent, rank = 1, unique = false),
         GroupingTerm(:cluster; mode = :indep)]
cluster2 = if has_cluster2
    push!(terms, GroupingTerm(:cluster2; mode = :indep))
    vec(reshape(Int.(data[:, 5]), p, n)[1, :])
else
    nothing
end
options = (; grouping = terms, cluster = clusters, cluster2)

@testset "Gaussian unit latent effect and independent cluster effects" begin
    @test clusters[1] == 2
    has_cluster2 && @test cluster2[1] == 4
    @test table.response == repeat(labels, n)
    @test table.unit == repeat(units; inner = p)
    fit = gllvm(@formula(value ~ 1), table; response = :response, unit = :unit, options...)
    legacy = gllvm(@formula(value ~ 1), (value = table.value, species = table.response, site = table.unit);
                   unit = units, options...)
    @test fit isa GroupedGaussianFit
    @test fit.converged && legacy.converged
    @test fit.incidences == legacy.incidences
    @test loglikelihood(fit) == loglikelihood(legacy)
    metrics, header = readdlm(joinpath(out, "r-fit.csv"), ',', Float64; header = true)
    @test vec(header) == ["loglik", "nobs", "dof", "sigma_eps"]
    ll, nn, k, sigma = vec(metrics)
    @test loglikelihood(fit) ≈ ll atol = 1e-6 rtol = 1e-6
    @test nobs(fit) == nn == p * n
    @test dof(fit) == k
    @test fit.sigma_eps ≈ sigma atol = 1e-6 rtol = 1e-4
    for term in terms
        level = term.name
        covariance = extract_Sigma(fit; level, part = :total).Sigma
        reference = readdlm(joinpath(out, "r-$level.csv"), ',', Float64)
        @info "Maximum absolute grouped covariance difference" level error = maximum(abs.(covariance .- reference))
        @test all(isapprox.(covariance, reference; atol = 1e-6, rtol = 1e-4))
    end
    r, header = readdlm(joinpath(out, "r-prediction.csv"), ',', Any; header = true)
    @test vec(header) == ["unit", "response", "fixed", "conditional"]
    lookup = Dict(label => i for (i, label) in enumerate(labels))
    unit_idx = Dict(unit => i for (i, unit) in enumerate(units))
    positions = [(lookup[label], unit_idx[unit]) for (unit, label) in eachrow(r[:, 1:2])]
    @test length(unique(positions)) == p * n
    fixed = predict(fit)
    @test fitted(fit) == fixed
    @test residuals(fit) == fit.response - fixed
    aligned = [fixed[i, j] for (i, j) in positions]
    @test all(isapprox.(aligned, r[:, 3]; atol = 1e-6, rtol = 1e-4))
    @test any(abs.(aligned .- r[:, 4]) .> 1e-3)
    conditional = predict(fit; re_form = :all)
    @test predict(fit; re_form = :zero) == fixed
    @test fitted(fit; re_form = :all) == conditional
    @test predict(fit; re_form = :all, type = :link) == conditional
    @test_throws ArgumentError predict(fit; re_form = :unsupported)
    aligned_conditional = [conditional[i, j] for (i, j) in positions]
    difference = maximum(abs.(aligned_conditional .- r[:, 4]))
    @info "Maximum absolute grouped conditional prediction difference" difference
    @test difference < 1e-4

    Y = reshape(table.value, p, n)
    wide = (unit = units, cluster = clusters, a = Y[1, :], b = Y[2, :], c = Y[3, :])
    formula = :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false) +
                indep(1 | cluster))
    selectors = if has_cluster2
        wide = merge(wide, (; cluster2))
        formula.args[3] = Expr(:call, :+, formula.args[3], :(indep(1 | cluster2)))
        (; unit = :unit, cluster = :cluster, cluster2 = :cluster2)
    else
        (; unit = :unit, cluster = :cluster)
    end
    wide_fit = gllvm(formula, wide; selectors...)
    @test wide_fit.converged
    @test wide_fit.incidences == fit.incidences
    @test loglikelihood(wide_fit) == loglikelihood(fit)
    @test predict(wide_fit) == fixed
    @test predict(wide_fit; re_form = :all) == conditional
    for term in terms
        @test extract_Sigma(wide_fit; level = term.name).Sigma ==
              extract_Sigma(fit; level = term.name).Sigma
    end
end
