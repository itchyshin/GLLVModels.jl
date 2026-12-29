# Check trials, point predictions and quantile bounds under a rank-one logit model.
using DelimitedFiles, Distributions, GLLVModels, Random, Test

out = only(ARGS)
data, header = readdlm(joinpath(out, "data.csv"), ','; header = true)
rows, row_header = readdlm(joinpath(out, "r-rows.csv"), ','; header = true)
table = (unit = Int.(data[:, 1]), response = String.(data[:, 2]), successes = Int.(data[:, 3]))
units = sort(unique(table.unit))
labels = sort(unique(table.response))
p, n = length(labels), length(units)
Y = reshape(table.successes, p, n)
N = reshape(Int.(data[:, 5]), p, n)
lookup = Dict(label => i for (i, label) in enumerate(labels))
positions = [(lookup[response], Int(unit)) for (unit, response) in eachrow(rows[:, 1:2])]
aligned(matrix) = [matrix[i, j] for (i, j) in positions]

@testset "Grouped binomial with varying trial counts" begin
    @test vec(header) == ["unit", "trait", "successes", "failures", "trials"]
    @test vec(row_header) == ["unit", "response", "link", "mean", "lower", "upper"]
    @test table.unit == repeat(units; inner = p)
    @test table.response == repeat(labels, n)
    @test length(unique(positions)) == length(Y)
    @test all(>(1), N) && length(unique(N)) > 1

    fit = gllvm(@formula(successes ~ 1), table; family = Binomial(), K = 1,
                response = :response, unit = :unit, N, hessian = :observed)
    legacy = fit_binomial_gllvm(Y; K = 1, N, hessian = :observed)
    @test fit.converged && legacy.converged
    @test loglikelihood(fit) == loglikelihood(legacy)
    metrics, names = readdlm(joinpath(out, "metrics.csv"), ',', Float64; header = true)
    @test vec(names) == ["loglik", "nobs", "dof", "aic", "bic"]
    ll, observed, params, r_aic, r_bic = vec(metrics)
    @test loglikelihood(fit) ≈ ll rtol = 1e-7
    @test nobs(fit, Y) == observed == length(Y)
    @test dof(fit) == params
    @test aic(fit) ≈ r_aic rtol = 1e-7
    @test bic(fit, Y) ≈ r_bic rtol = 1e-7

    links = predict(fit, Y; type = :link, modes = :training, N)
    probability = predict(fit, Y; type = :response, modes = :training, N)
    @test fitted(fit, Y; N) ≈ probability
    lower = cdf.(Binomial.(N, probability), Y .- 1)
    upper = cdf.(Binomial.(N, probability), Y)
    for (column, matrix) in ((3, links), (4, probability), (5, lower), (6, upper))
        difference = maximum(abs.(aligned(matrix) .- rows[:, column]))
        @info "Grouped binomial difference" quantity = row_header[column] difference
        @test all(isapprox.(aligned(matrix), rows[:, column]; atol = 1e-4, rtol = 1e-4))
    end
    rq = residuals(fit, Y; type = :dunnsmyth, N, rng = Xoshiro(41))
    uniforms = cdf.(Ref(Normal()), rq)
    @test all(lower .- eps() .<= uniforms .<= upper .+ eps())
end

@testset "Wide binomial pairs with named and unnamed responses" begin
    wide = (unit = units, a_s = Y[1, :], a_f = N[1, :] .- Y[1, :],
            b_s = Y[2, :], b_n = N[2, :], c_s = Y[3, :], c_f = N[3, :] .- Y[3, :])
    formula = :(responses(a = cbind(a_s, a_f), b = cbind(b_s, b_n - b_s), cbind(c_s, c_f)) ~
                1 + latent(1 | unit, d = 1, unique = false))
    fit = gllvm(formula, wide; unit = :unit, family = Binomial())
    @test fit isa GLLVModels.BinomialFit
    @test fit.converged
    metrics, _ = readdlm(joinpath(out, "metrics.csv"), ',', Float64; header = true)
    @test loglikelihood(fit) ≈ metrics[1, 1] rtol = 1e-7
    @test aic(fit) ≈ metrics[1, 4] rtol = 1e-7
    @test bic(fit, Y) ≈ metrics[1, 5] rtol = 1e-7
    links = predict(fit, Y; N, type = :link, modes = :training)
    @test all(isapprox.(aligned(links), rows[:, 3]; atol = 1e-4, rtol = 1e-4))
    alias = :(traits(a = cbind(a_s, a_f), b = cbind(b_s, b_n - b_s), cbind(c_s, c_f)) ~
              1 + latent(1 | unit, d = 1, unique = false))
    @test loglikelihood(gllvm(alias, wide; unit = :unit, family = Binomial())) == loglikelihood(fit)
    @test_throws ArgumentError gllvm(formula, wide; unit = :unit, family = Poisson())
    @test_throws ArgumentError gllvm(formula, merge(wide, (a_f = fill(-1, n),)); unit = :unit, family = Binomial())
    @test_throws ArgumentError gllvm(formula, merge(wide, (a_f = fill(1.5, n),)); unit = :unit, family = Binomial())
    @test_throws ArgumentError gllvm(formula, merge(wide, (b_n = fill(0, n),)); unit = :unit, family = Binomial())
    @test_throws ArgumentError gllvm(formula, merge(wide, (a_f = fill(typemax(Int), n),)); unit = :unit, family = Binomial())
    bad = :(responses(a = cbind(a_s, a_f), a = cbind(b_s, b_n)) ~ 1 + latent(1 | unit, unique = false))
    @test_throws ArgumentError gllvm(bad, wide; unit = :unit, family = Binomial())
end

@testset "Wide mixed trial counts with unavailable measurements" begin
    values, headers = readdlm(joinpath(out, "mixed_data.csv"), ',', Any; header = true)
    observed, _ = readdlm(joinpath(out, "mixed_links.csv"), ',', Any; header = true)
    count_column(name) = Union{Missing,Int}[v == "NA" ? missing : Int(v)
                                          for v in values[:, only(findall(==(name), vec(headers)))]]
    wide = (unit = Int.(count_column("unit")), mixed_a = count_column("mixed_a"),
            b_s = count_column("successes.b"), b_f = count_column("failures.b"),
            c_s = count_column("successes.c"), c_f = count_column("failures.c"))
    formula = :(responses(mixed_a, b = cbind(b_s, b_f), c = cbind(c_s, c_f)) ~
                1 + latent(1 | unit, d = 1, unique = false))
    fit = gllvm(formula, wide; unit = :unit, family = Binomial())
    @test fit.converged
    @test loglikelihood(fit) ≈ parse(Float64, readline(joinpath(out, "mixed_ll.txt"))) rtol = 1e-7
    pairs = (wide.b_s .+ wide.b_f, wide.c_s .+ wide.c_f)
    Ym = stack((Int.(wide.mixed_a), coalesce.(wide.b_s, 0), coalesce.(wide.c_s, 0)); dims = 1)
    Nm = stack((ones(Int, n), coalesce.(pairs[1], 0), coalesce.(pairs[2], 0)); dims = 1)
    mask = Nm .> 0
    @test nobs(fit, Ym; mask) == size(observed, 1) == 296
    links = predict(fit, Ym; N = Nm, mask, type = :link, modes = :training)
    key = Dict("mixed_a" => 1, "b" => 2, "c" => 3)
    keys = [(key[label], unit) for (unit, label) in eachrow(observed[:, 1:2])]
    @test length(unique(keys)) == count(mask)
    @test all(mask[i, j] for (i, j) in keys)
    @test all(isapprox.([links[i, j] for (i, j) in keys], observed[:, 3];
                       atol = 1e-4, rtol = 1e-4))
    mu = predict(fit, Ym; N = Nm, mask, modes = :training)
    lower = [cdf(Binomial(Nm[i, j], mu[i, j]), Ym[i, j] - 1) for (i, j) in keys]
    upper = [cdf(Binomial(Nm[i, j], mu[i, j]), Ym[i, j]) for (i, j) in keys]
    @test all(isapprox.(lower, observed[:, 4]; atol = 1e-4, rtol = 1e-4))
    @test all(isapprox.(upper, observed[:, 5]; atol = 1e-4, rtol = 1e-4))
    rq = residuals(fit, Ym; N = Nm, mask, rng = Xoshiro(41))
    uniforms = [cdf(Normal(), rq[i, j]) for (i, j) in keys]
    @test all(lower .- eps() .<= uniforms .<= upper .+ eps())
end
