using DelimitedFiles, GLLVModels, Test
using StatsModels: EffectsCoding, termvars

out = only(ARGS)
rows = readdlm(joinpath(out, "data.csv"), ','; skipstart = 1)
data = (unit = Int.(rows[:, 1]), response = String.(rows[:, 2]),
        treatment = String.(rows[:, 3]),
        value = Union{Missing,Float64}[v == "NA" ? missing : v for v in rows[:, 4]])

@testset "Saved Gaussian design with fitted factor contrasts" begin
    fit = gllvm(@formula(value ~ 1 + treatment), data;
                response = :response, unit = :unit, K = 1,
                contrasts = Dict(:treatment => EffectsCoding(base = "urban")), keep_data = true)
    @test fit.converged
    reference = readdlm(joinpath(out, "matrix.csv"), ',', Float64; skipstart = 1)
    keys = [(unit, label) for (unit, label, value) in zip(data.unit, data.response, data.value)
            if !ismissing(value)]
    observed = modelmatrix(fit)
    @test size(observed) == (174, 5) == size(reference)
    @test length(unique(keys)) == size(observed, 1)
    @test observed == reference[sortperm(keys), :]
    metrics = readdlm(joinpath(out, "metrics.csv"), ',', Float64; skipstart = 1)
    @test loglikelihood(fit) ≈ metrics[1, 1] atol = 1e-6 rtol = 0
    @test dof_residual(fit) == metrics[1, 2]
    r_se = readdlm(joinpath(out, "r-masked-se.csv"), ',', Any; skipstart = 1)
    @test replace.(r_se[:, 1], "trait" => "response") ==
        ["responsea", "responseb", "responsec", "treatment1", "treatment2"]
    se = standard_errors(fit)
    @test se.pd_hessian
    @test se.se[1:5] ≈ Float64.(r_se[:, 2]) atol = 2e-6 rtol = 0
    @test se == standard_errors(fit, fit.integration.data.responses)
end

@testset "Measured training frame and fixed-effect terms" begin
    f = @formula(value ~ 1 + treatment)
    coding = Dict(:treatment => EffectsCoding(base = "urban"))
    retained = gllvm(f, data; response = :response, unit = :unit, K = 1,
                     contrasts = coding, keep_data = true)
    ordinary = gllvm(f, data; response = :response, unit = :unit, K = 1, contrasts = coding)
    returned = modelframe(retained)
    reference = readdlm(joinpath(out, "frame.csv"), ','; skipstart = 1)
    key = [(u, r) for (u, r, y) in zip(data.unit, data.response, data.value) if !ismissing(y)]
    sort_order = sortperm(key)
    @test retained isa typeof(ordinary)
    @test loglikelihood(ordinary) == loglikelihood(retained)
    @test_throws ArgumentError modelframe(ordinary)
    @test_throws ArgumentError terms(ordinary)
    @test propertynames(returned) == (:value, :response, :treatment)
    @test length(returned.value) == nobs(retained) == size(reference, 1)
    @test returned.value ≈ Float64.(reference[sort_order, 1])
    @test returned.response == reference[sort_order, 2]
    @test returned.treatment == reference[sort_order, 3]
    @test termvars(terms(retained).lhs) == [:value]
    labels = replace.(readlines(joinpath(out, "terms.txt")), "trait" => "response")
    @test termvars(terms(retained).rhs) == Symbol.(labels)
    returned.value[1] = -1000.0
    @test modelframe(retained).value ≈ Float64.(reference[sort_order, 1])
    data.treatment[1] = "changed"
    @test modelframe(retained).treatment == reference[sort_order, 3]
    data.treatment[1] = String(rows[1, 3])

    observed = .!ismissing.(data.value)
    value = coalesce.(data.value, 0.0)
    complete = merge(data, (; value))
    # Keep the full grid to exercise the exact Gaussian fit without integration data.
    @test any(.!observed)
    complete_fit = gllvm(f, complete; response = :response, unit = :unit, K = 1,
                         contrasts = coding, keep_data = true)
    @test complete_fit.converged
    @test complete_fit.integration === nothing
    @test size(modelmatrix(complete_fit)) == (length(value), 5)
    @test length(modelframe(complete_fit).value) == length(value)
    @test_throws ArgumentError gllvm(f, data; response = :response, unit = :unit, K = 1,
                                     family = GLLVModels.Poisson(), keep_data = true)
end

@testset "Wide fixed-effect terms" begin
    labels = replace.(readlines(joinpath(out, "wide-terms.txt")), "trait" => "response")
    wide = (unit = collect(1:6), a = [2.0, 0.5, -0.5, 1.0, 1.7, 0.7],
            b = [0.8, -1.1, 1.0, 1.9, 0.3, -0.4],
            c = [1.3, 0.7, 2.5, -0.4, -0.1, 0.9])
    fit = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false)), wide; unit = :unit)
    @test termvars(terms(fit).rhs) == Symbol.(labels)
    @test termvars(terms(fit).lhs) == [:value]
end
