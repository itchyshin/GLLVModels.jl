# Pass generate OUTDIR, then run poisson_checkpoint.R, then pass compare OUTDIR.
using DelimitedFiles, Distributions, GLLVModels, Random, Test

mode, directory = ARGS
responses = ["a", "b", "c", "d"]
fixture = joinpath(directory, "counts.csv")

if mode == "generate"
    rng = MersenneTwister(122604)
    n = 100
    loadings = [0.65, -0.55, 0.45, 0.75]
    intercepts = log.([4.0, 4.5, 3.0, 4.0])
    means = exp.(intercepts .+ loadings * randn(rng, n)')
    counts = rand.(Ref(rng), Poisson.(means))
    mkpath(directory)
    open(fixture, "w") do file
        println(file, "unit,response,value")
        for j in 1:n, i in eachindex(responses)
            println(file, j, ',', responses[i], ',', counts[i, j])
        end
    end
elseif mode == "compare"
    data, data_header = readdlm(fixture, ',', Any; header = true)
    @test vec(data_header) == ["unit", "response", "value"]
    units = sort(unique(Int.(data[:, 1])))
    table = (unit = Int.(data[:, 1]), response = String.(data[:, 2]), value = Int.(data[:, 3]))
    Y = reshape(table.value, length(responses), length(units))
    reference, reference_header = readdlm(joinpath(directory, "r-rows.csv"), ',', Any; header = true)
    @test vec(reference_header) == ["unit", "response", "link", "mean", "fixed_link", "fixed_mean",
                                    "pearson", "cdf_lower", "cdf_upper"]
    response_index = Dict(label => idx for (idx, label) in enumerate(responses))
    unit_index = Dict(label => idx for (idx, label) in enumerate(units))
    keys = [(response_index[label], unit_index[unit]) for (unit, label) in eachrow(reference[:, 1:2])]
    @test sort(keys) == sort(vec([(i, j) for i in eachindex(responses), j in eachindex(units)]))
    row_values(matrix) = [matrix[i, j] for (i, j) in keys]

    @testset "Same one-axis Poisson model and legacy Julia fit" begin
        fit = gllvm(@formula(value ~ 1), table; family = Poisson(), K = 1, response = :response, unit = :unit)
        legacy = fit_poisson_gllvm(Y; K = 1)
        @test fit.converged && legacy.converged
        @test size(fit.Λ) == (length(responses), 1)
        @test fit.link isa GLLVModels.LogLink
        @test loglikelihood(fit) ≈ loglikelihood(legacy) atol = 1e-10 rtol = 0
        wide = (unit = units, a = Y[1, :], b = Y[2, :], c = Y[3, :], d = Y[4, :])
        wide_formula = :(responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = false))
        wide_fit = gllvm(wide_formula, wide; family = Poisson(), unit = :unit)
        @test wide_fit isa typeof(legacy)
        @test loglikelihood(wide_fit) ≈ loglikelihood(legacy) atol = 1e-10 rtol = 0
        @test predict(wide_fit, Y) ≈ predict(legacy, Y)
        @test residuals(wide_fit, Y; type = :pearson) ≈ residuals(legacy, Y; type = :pearson)
        @test_throws ArgumentError gllvm(:(responses(a, b, c, d) ~ 1 + latent(1 | unit)),
                                         wide; family = Poisson(), unit = :unit)
        bad_counts = merge(wide, (a = wide.a .- 0.25,))
        @test_throws ArgumentError gllvm(wide_formula, bad_counts; family = Poisson(), unit = :unit)

        r_loglik = only(readdlm(joinpath(directory, "r-loglik.txt")))
        @info "Maximum absolute Poisson fit differences" loglik = abs(loglikelihood(fit) - r_loglik)
        @test loglikelihood(fit) ≈ r_loglik rtol = 1e-6
        metrics, metric_names = readdlm(joinpath(directory, "r-fit-metrics.csv"), ',', Float64; header = true)
        @test vec(metric_names) == ["nobs", "dof", "aic", "bic"]
        r_nobs, r_dof, r_aic, r_bic = vec(metrics)
        @test nobs(fit, Y) == r_nobs == length(Y)
        @test dof(fit) == r_dof == 2 * length(responses)
        @test aic(fit) ≈ r_aic rtol = 1e-6
        @test bic(fit, Y) ≈ r_bic rtol = 1e-6

        r_covariance = readdlm(joinpath(directory, "r-covariance.csv"), ',', Float64)
        covariance = fit.Λ * fit.Λ'
        @info "Maximum absolute Poisson covariance difference" error = maximum(abs.(covariance .- r_covariance))
        @test all(isapprox.(covariance, r_covariance; atol = 1e-4, rtol = 1e-4))

        @testset "Predictions by response and unit" begin
            link = predict(fit, Y; type = :link, modes = :training)
            mean_response = predict(fit, Y; type = :response, modes = :training)
            @test predict(fit, Y) == predict(fit, Y; type = :response, modes = :refit)
            @test mean_response ≈ exp.(link)
            @test predict(fit, Y) ≈ mean_response
            @test fitted(fit, Y) ≈ mean_response
            @test_throws ArgumentError predict(fit, Y; type = :unsupported)
            @test_throws ArgumentError predict(fit, Y; modes = :unsupported)
            fixed_link = repeat(fit.β, 1, size(Y, 2))
            for (matrix, column) in ((link, 3), (mean_response, 4), (fixed_link, 5), (exp.(fixed_link), 6))
                error = maximum(abs.(row_values(matrix) .- Float64.(reference[:, column])))
                @info "Maximum absolute Poisson prediction difference" quantity = reference_header[column] error
                @test all(isapprox.(row_values(matrix), reference[:, column]; atol = 1e-4, rtol = 1e-4))
            end

            @testset "Fitted diagnostics and exact Poisson CDF" begin
                pearson = residuals(fit, Y; type = :pearson)
                @test pearson ≈ (Y .- mean_response) ./ sqrt.(mean_response)
                @test all(isapprox.(row_values(pearson), reference[:, 7]; atol = 1e-4, rtol = 1e-4))
                lower = cdf.(Poisson.(mean_response), Y .- 1)
                upper = cdf.(Poisson.(mean_response), Y)
                @info "Maximum absolute Poisson diagnostic differences" pearson = maximum(abs.(row_values(pearson) .- reference[:, 7])) cdf_lower = maximum(abs.(row_values(lower) .- reference[:, 8])) cdf_upper = maximum(abs.(row_values(upper) .- reference[:, 9]))
                @test all(isapprox.(row_values(lower), reference[:, 8]; atol = 1e-4, rtol = 0))
                @test all(isapprox.(row_values(upper), reference[:, 9]; atol = 1e-4, rtol = 0))
                rng() = MersenneTwister(92)
                ds = residuals(fit, Y; type = :dunnsmyth, rng = rng())
                @test ds == residuals(fit, Y; rng = rng())
                pit = cdf.(Ref(Normal()), ds)
                @test all(lower .- eps() .<= pit .<= upper .+ eps())
                diagnostics = fit_diagnostic_table(fit; y = Y)
                statuses = Dict(zip(diagnostics.check, diagnostics.status))
                @test statuses["converged"] == :pass
                @test statuses["loadings_finite"] == :pass
                r_health, _ = readdlm(joinpath(directory, "r-health.csv"), ',', String; header = true)
                r_statuses = Dict(component => status for (component, status) in eachrow(r_health))
                @test r_statuses["optimizer_convergence"] == "PASS"
                @test r_statuses["pd_hessian"] == "PASS" && statuses["pd_hessian"] == :unavailable
                @test r_statuses["max_gradient"] == "PASS" && statuses["gradient_ok"] == :unavailable
                @test nobs(fit, Y) == length(Y)
            end
        end
    end
    println("Julia Poisson checkpoint passed")
else
    error("Choose generate or compare.")
end
