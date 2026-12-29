using DelimitedFiles, GLLVModels, Statistics, Test
out = only(ARGS)
@testset "Lognormal intercept and latent fits against pinned R" begin
    data = readdlm(joinpath(out, "lognormal-data.csv"), ',', Any; skipstart = 1)
    Y = permutedims(reshape(Float64.(data[:, 3]), :, 2))
    expected = readdlm(joinpath(out, "lognormal-model.csv"), ',', Float64; skipstart = 1)
    units = sort(unique(Int.(data[:, 1])))
    counts = (; unit = units, a = collect(Y[1, :]), b = collect(Y[2, :]))
    rows = (; unit = Int.(data[:, 1]), response = String.(data[:, 2]), value = Float64.(data[:, 3]))
    family = lognormal()
    @test family === Lognormal()
    @test lognormal(link = "log") === family
    @test lognormal(:log) === family
    @test_throws ArgumentError lognormal("identity")
    @test_throws ArgumentError lognormal("inverse")
    intercept = gllvm(:(responses(a, b) ~ 1), counts; unit = :unit, family)
    native = gllvm(@formula(value ~ 1), rows; K = 0, response = :response, unit = :unit, family)
    @test intercept.converged
    @test size(intercept.Λ) == (2, 0)
    @test native.β == intercept.β
    @test intercept.β ≈ expected[:, 1] atol = 1e-5 rtol = 0
    @test intercept.β ≈ vec(mean(log.(Y); dims = 2)) atol = 1e-12 rtol = 0
    @test intercept.σ ≈ expected[1, 2] atol = 1e-6 rtol = 0
    @test loglikelihood(intercept) ≈ expected[1, 3] atol = 1e-6 rtol = 0
    prediction = vec(permutedims(predict(intercept, Y)))
    rate_gap = maximum(abs, prediction - Float64.(data[:, 4]))
    @test rate_gap < 1e-5
    @test prediction ≈ repeat(exp.(intercept.β .+ intercept.σ^2 / 2); inner = size(Y, 2))
    wald = confint(intercept, Y; method = :wald, parm = "beta")
    @test wald.pd_hessian
    @test wald.se ≈ expected[:, 4] atol = 1e-5 rtol = 0
    @test_throws ArgumentError fit_gllvm(ones(2, 4); family, K = 0)
    @test_throws ArgumentError gllvm(:(responses(a, b) ~ 1), counts; unit = :unit, family, offset = 0.1)
    @info "Lognormal intercept agreement" rate_gap loglik_gap=abs(loglikelihood(intercept) - expected[1, 3]) se_gap=maximum(abs, wald.se - expected[:, 4])
    values = readdlm(joinpath(out, "lognormal-latent-data.csv"), ',', Float64; skipstart = 1)
    Y = permutedims(values[:, 2:4])
    comparison = vec(readdlm(joinpath(out, "lognormal-latent-model.csv"), ',', Float64; skipstart = 1))
    r_cov = readdlm(joinpath(out, "lognormal-latent-cov.csv"), ',', Float64; skipstart = 1)
    wide = (; unit = Int.(values[:, 1]), a = values[:, 2], b = values[:, 3], c = values[:, 4])
    latent = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false)),
                   wide; unit = :unit, family)
    native = fit_gllvm(Y; family = Lognormal(), K = 1)
    @test latent.Λ == native.Λ
    @test latent.converged
    @test latent.β ≈ comparison[1:3] atol = 1e-5 rtol = 0
    @test latent.σ ≈ comparison[4] atol = 1e-5 rtol = 0
    @test loglikelihood(latent) ≈ comparison[5] atol = 1e-6 rtol = 0
    covariance_gap = maximum(abs, latent.Λ * latent.Λ' - r_cov)
    @test covariance_gap < 1e-4
    reference = readdlm(joinpath(out, "lognormal-latent-prediction.csv"), ',', Any; skipstart = 1)
    @test Int.(reference[:, 1]) == repeat(Int.(values[:, 1]); outer = 3)
    @test String.(reference[:, 2]) == repeat(["a", "b", "c"]; inner = size(Y, 2))
    pred = vec(permutedims(predict(latent, Y; type = :response)))
    prediction_gap = maximum(abs, pred - Float64.(reference[:, 3]))
    @test prediction_gap < 1e-4
    @info "Lognormal latent agreement" covariance_gap prediction_gap likelihood_gap=abs(loglikelihood(latent) - comparison[5])
end
@testset "Censored Poisson long formulas against pinned R" begin
    data = readdlm(joinpath(out, "censored-data.csv"), ',', Any; skipstart = 1)
    expected = readdlm(joinpath(out, "censored-model.csv"), ',', Float64; skipstart = 1)
    Y = permutedims(reshape(Int.(data[:, 3]), :, 2))
    censored = permutedims(reshape(Bool.(Int.(data[:, 4])), :, 2))
    family = censored_poisson()
    @test family === CensoredPoisson()
    @test censored_poisson("log") === family
    @test_throws ArgumentError censored_poisson("identity")
    options = (; response = :response, unit = :unit, family)
    rows = (; unit = Int.(data[:, 1]), response = String.(data[:, 2]),
             value = Int.(data[:, 3]), censored = Int.(data[:, 4]))
    # Scramble across units and responses so test success requires label-based reshaping.
    order = sortperm(eachindex(rows.unit); by = i -> (rows.unit[i], rows.response[i]), rev = true)
    shuffled = map(col -> col[order], rows)
    fit = gllvm(:(cbind(value, censored) ~ 1), shuffled; options...)
    selected = gllvm(@formula(value ~ 1), rows; options..., K = 0, censored = :censored)
    native = fit_gllvm(Y; family = CensoredPoisson(), K = 0, censored)
    @test fit.converged
    @test fit.β == native.β == selected.β
    @test fit.Nc == native.Nc == selected.Nc
    @test any((fit.Yc .== 0) .& (fit.Nc .== 0))
    @test fit.β ≈ expected[:, 1] atol = 1e-5 rtol = 0
    @test loglikelihood(fit) ≈ expected[1, 2] atol = 1e-6 rtol = 0
    wald = confint(fit, Y; method = :wald, parm = "beta")
    @test wald.pd_hessian
    @test wald.se ≈ expected[:, 3] atol = 1e-5 rtol = 0
    invalid = merge(rows, (; censored = [2; rows.censored[2:end]]))
    @test_throws ArgumentError gllvm(:(cbind(value, censored) ~ 1), invalid; options...)
    zero_limit = merge(rows, (; value = [0; rows.value[2:end]], censored = [1; rows.censored[2:end]]))
    @test_throws ArgumentError gllvm(:(cbind(value, censored) ~ 1), zero_limit; options...)
    @test_throws ArgumentError gllvm(:(cbind(value, nonexistent) ~ 1), rows; options...)
    @info "Censored Poisson agreement" coefficient_gap=maximum(abs, fit.β - expected[:, 1]) likelihood_gap=abs(loglikelihood(fit) - expected[1, 2]) se_gap=maximum(abs, wald.se - expected[:, 3])

    data = readdlm(joinpath(out, "censored-masked.csv"), ',', Any; skipstart = 1)
    target = readdlm(joinpath(out, "censored-masked-model.csv"), ',', Float64; skipstart = 1)
    flags = Union{Missing,Int}[x == "NA" ? missing : Int(x) for x in data[:, 4]]
    masked_rows = merge(rows, (; censored = flags))
    masked = gllvm(:(cbind(value, censored) ~ 1), masked_rows; options...)
    @test masked.converged
    @test masked.β ≈ target[:, 1] atol = 1e-5 rtol = 0
    @test loglikelihood(masked) ≈ target[1, 2] atol = 1e-6 rtol = 0
    @info "Censored Poisson masked fit agreement" likelihood_gap=abs(loglikelihood(masked) - target[1, 2])
end
