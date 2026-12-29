using GLLVModels, DelimitedFiles, Distributions, LinearAlgebra, Test
out = only(ARGS)
raw = readdlm(joinpath(out, "wide.csv"), ',', Any; header = true)[1]
K, labels = readdlm(joinpath(out, "kernel.csv"), ',', Float64; header = true)
response_names = ["a", "b", "c"]
units = String.(raw[:, 1])
Y = Float64.(raw[:, 3:5])
wide = (; unit = units, group = units, a = Y[:, 1], b = Y[:, 2], c = Y[:, 3])
long = (; unit = repeat(units, 3), group = repeat(units, 3),
         response = repeat(response_names; inner = length(units)), value = vec(Y))
priors = (; prior = ["gamma(0.2,2.6)", "gamma(0.32,3.8)"],
          class = fill("unique_variance", 2), kernel = fill("oak", 2),
          trait = ["a", "c"], scale = fill("natural_sd", 2))
options = (; unit = :unit, kernel_env = (; K), kernel_labels = String.(vec(labels)),
           sigma_eps_fixed = 0.18)
forms = (wide = :(responses(a,b,c) ~ 1 + kernel_latent(group,K,name="oak",d=1,unique=true)),
         long = :(value ~ 0 + response + kernel_latent(group,K,name="oak",d=1,unique=true)))
@testset "Ordinary named Gaussian kernel SD priors" begin
    for (key, data) in ((:wide, wide), (:long, long))
        fit = gllvm(forms[key], data; options..., control = gllvmTMBcontrol(; priors))
        @test fit isa GLLVModels.PenalizedGaussianSourcesFit
        @test fit.convergence_status === :converged
        expected = vec(readdlm(joinpath(out, "$key-objective.csv"), ',', Float64; header = true)[1])
        estimates = [loglikelihood(fit), fit.log_prior, fit.objective]
        println(key, " objective deviations ", estimates - expected)
        @test estimates ≈ expected atol=6e-6 rtol=0
        @test nobs(fit) == 3 * length(units)
        @test fit.objective ≈ loglikelihood(fit) + fit.log_prior atol=1e-12
        @test [row.trait for row in fit.prior_targets] == [:a,:c]
        @test all(row -> row.kernel === :oak && row.measure === :natural_sd && !row.jacobian, fit.prior_targets)
        hand = sum(logpdf(Gamma(row.shape, inv(row.rate)), exp(fit.parameters[row.parameter_index]))
                   for row in fit.prior_targets)
        @test hand ≈ fit.log_prior atol=1e-12
        psi_rows = readdlm(joinpath(out, "$key-psi.csv"), ',', Any; header = true)[1]
        psi = exp.(2 .* fit.parameters[7:9])
        @test psi ≈ Float64.(psi_rows[:, 2]) atol=1e-5 rtol=0
        expected_covariance = readdlm(joinpath(out, "$key-cov.csv"), ',', Float64; header = true)[1]
        @test only(fit.trait_covariances) ≈ expected_covariance atol=1e-5 rtol=0
        expected_prediction = readdlm(joinpath(out, "$key-pred.csv"), ',', Any; header = true)[1]
        reference = Dict((row[1], row[3]) => Float64(row[4]) for row in eachrow(expected_prediction))
        table = predict(fit; format = :table)
        @test length(reference) == length(table.est)
        @test nobs(fit) == length(fitted(fit))
        @test fitted(fit) == table.est
        delta = maximum(abs(e - reference[(u,r)]) for (u,r,e) in zip(table.unit,table.response,table.est))
        println(key, " prediction delta ", delta)
        @test delta < 1e-5
    end
    unpenalized = gllvm(forms.wide, wide; options...)
    empty = gllvm(forms.wide, wide; options..., control = gllvmTMBcontrol(priors = NamedTuple[]))
    @test empty isa GaussianSourcesFit
    @test loglikelihood(empty) == loglikelihood(unpenalized)
    @test fitted(empty) == fitted(unpenalized)
    @test_throws ArgumentError gllvm(forms.wide, wide; options..., priors, control=gllvmTMBcontrol(; priors))
    unknown = merge(priors, (; trait = ["missing","c"]))
    @test_throws ArgumentError gllvm(forms.wide, wide; options..., control=gllvmTMBcontrol(priors=unknown))
    @test_throws ArgumentError gllvm(forms.wide, wide; options..., control=gllvmTMBcontrol(; priors),
                                    trait_names = ["c","b","a"])
end

x = cos.(collect(eachindex(units)) ./ 4)
Y = Float64.(raw[:, 3:5])
mixed_wide = merge(wide, (; x))
mixed_long = merge(long, (; x = repeat(x, 3)))
prior = (;
    prior = ["gamma(0.2,2.6)", "normal(-0.25,0.3)", "gamma(0.32,3.8)", "student_t(0.1,0.5,5)"],
    class = ["unique_variance", "fixef", "unique_variance", "fixef"],
    coef = ["", "traita", "", "x"], dpar = ["", "mu", "", "mu"],
    trait = ["a", "", "c", ""], kernel = ["oak", "", "oak", ""],
    scale = ["natural_sd", "link", "natural_sd", "link"])
models = (
    ("wide", :(responses(c, a, b) ~ 1 + shared(x) + kernel_latent(group, K, name="oak", d=1, unique=true)),
     mixed_wide, ["c", "a", "b"]),
    ("long", :(value ~ 0 + response + x + kernel_latent(group, K, name="oak", d=1, unique=true)),
     mixed_long, ["a", "b", "c"]))
@testset "Mixed Gaussian kernel priors with reordered response columns" begin
    for (key, formula, data, response_order) in models
        fit = gllvm(formula, data; options..., control = gllvmTMBcontrol(priors = prior))
        a = findfirst(==("a"), response_order)
        c = findfirst(==("c"), response_order)
        n_before_psi = length(coef(fit)) + length(response_order)
        a_sd, c_sd = exp.(fit.parameters[n_before_psi .+ [a, c]])
        fixed = logpdf(Normal(-0.25, 0.3), coef(fit)[a]) +
                logpdf(TDist(5), (coef(fit)[4] - 0.1) / 0.5) - log(0.5)
        psi = logpdf(Gamma(2.6, 0.2 / 2.6), a_sd) +
              logpdf(Gamma(3.8, 0.32 / 3.8), c_sd)
        expected = vec(readdlm(joinpath(out, "$key-mixed-objective.csv"), ',', Float64; header = true)[1])
        actual = [loglikelihood(fit), fixed, psi, fit.objective]
        @test fit.convergence_status === :converged
        @test fit.log_prior ≈ fixed + psi atol=1e-11
        @test actual ≈ expected atol=8e-6 rtol=0
        fix = filter(row -> row.target === :fixef, fit.prior_targets)
        @test [row.parameter_index for row in fix] == [a, 4]
        named = readdlm(joinpath(out, "$key-mixed-coef.csv"), ',', Any; header = true)[1]
        @test named[:, 1] == vcat("trait" .* response_order, ["x"])
        @test coef(fit) ≈ Float64.(named[:, 2]) atol=8e-6 rtol=0
        rows = readdlm(joinpath(out, "$key-mixed-pred.csv"), ',', Any; header = true)[1]
        reference = Dict((row[1], row[3]) => Float64(row[4]) for row in eachrow(rows))
        training = predict(fit; format = :table)
        @test length(reference) == nobs(fit) == length(training.est)
        delta = maximum(abs(v - reference[(u,r)]) for (u,r,v) in zip(training.unit, training.response, training.est))
        println(key, " criterion deltas ", actual - expected, " prediction delta ", delta)
        @test delta < 8e-6
    end

    duplicate = merge(prior, (; coef = ["", "traita", "", "trait_2"]))
    @test_throws r"duplicate or overlapping target" gllvm(models[1][2], mixed_wide;
        options..., control = gllvmTMBcontrol(priors = duplicate))

    # An exact Julia coefficient name retains its existing meaning even
    # when the same string could be interpreted as an R response alias.
    collision = GLLVModels._QuotedKernelPriorTable(
        [(; prior = "normal(0,1)", class = "fixef", coef = "trait_1")], ["a", "_1"])
    rows = GLLVModels._source_prior_table(collision, ["trait_1", "trait_2"])
    @test only(rows).coef == "trait_1"
end

masked_csv, _ = readdlm(joinpath(out, "masked-wide.csv"), ',', Any; header = true)
masked_Y = map(value -> value == "NA" ? missing : Float64(value), masked_csv[:, 3:5])
masked_wide = (; unit = units, group = units, a = masked_Y[:, 1], b = masked_Y[:, 2], c = masked_Y[:, 3])
# Deliberately change input row order independently of the fit's grid order.
masked_long = map(reverse, merge(long, (; value = vec(masked_Y))))
wide_units = repeat(units; inner = 3)
wide_responses = repeat(response_names; outer = length(units))
observed = .!ismissing.(vec(permutedims(masked_Y)))
masked_forms = (
    ("wide", forms.wide, masked_wide, wide_units, wide_responses, observed),
    ("long", forms.long, masked_long, masked_long.unit, masked_long.response, .!ismissing.(masked_long.value)),
)
@testset "Named Gaussian source priors with masked responses" begin
    for (shape, formula, data, unit_order, response_order, measured) in masked_forms, policy in ("include", "drop")
        fit = gllvm(formula, data; options..., missing = miss_control(response = policy),
                    control = gllvmTMBcontrol(; priors))
        key = "masked-$shape-$policy"
        expected = vec(readdlm(joinpath(out, "$key-objective.csv"), ',', Float64; header = true)[1])
        actual = [loglikelihood(fit), fit.log_prior, fit.objective, nobs(fit)]
        println(key, " deviations ", actual - expected)
        @test fit.convergence_status === :converged
        @test actual ≈ expected atol=1e-5 rtol=0
        @test nobs(fit) == 60
        covariance = kron(K, only(fit.trait_covariances)) + 0.18^2 * I
        observed_covariance = cholesky(Symmetric(covariance[observed, observed]))
        y = Float64.(vec(permutedims(masked_Y))[observed])
        residual = y - fit.mean_design[observed, :] * coef(fit)
        manual = -0.5 * (length(y) * log(2pi) + logdet(observed_covariance) +
                         dot(residual, observed_covariance \ residual))
        @test loglikelihood(fit) ≈ manual atol=1e-10 rtol=0

        rows, _ = readdlm(joinpath(out, "$key-pred.csv"), ',', Any; header = true)
        reference = Dict((row[1], row[3]) => Float64(row[4]) for row in eachrow(rows))
        table = predict(fit; format = :table)
        report = policy == "include" ? trues(length(measured)) : measured
        @test table.unit == unit_order[report]
        @test table.response == response_order[report]
        @test length(table.est) == length(reference) == (policy == "include" ? 66 : 60)
        @test fitted(fit) == table.est
        @test count(==("s19"), table.unit) == (policy == "include" ? 3 : 0)
        pred_delta = maximum(abs(e - reference[(u,r)]) for (u,r,e) in zip(table.unit,table.response,table.est))
        println(key, " prediction delta ", pred_delta)
        @test pred_delta < 1e-5
        expected_covariance = readdlm(joinpath(out, "$key-cov.csv"), ',', Float64; header = true)[1]
        @test only(fit.trait_covariances) ≈ expected_covariance atol=1e-5 rtol=0
    end
    @test_throws ArgumentError gllvm(forms.wide, masked_wide; options..., control=gllvmTMBcontrol(; priors))
    @test_throws ArgumentError gllvm(forms.wide, masked_wide; options..., missing=miss_control(response="include"))
end
