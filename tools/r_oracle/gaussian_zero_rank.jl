using DelimitedFiles, GLLVModels, Random, Statistics, Test

out = only(ARGS)
@testset "Rank-zero Gaussian ML on retained long data" begin
    for name in ("intercepts", "shared-slope", "masked-slope")
        cells = readdlm(joinpath(out, "$name-data.csv"), ',', Any; skipstart = 1)
        y = Union{Missing,Float64}[v == "NA" ? missing : Float64(v) for v in cells[:, 3]]
        table = (; unit = Int.(cells[:, 1]), response = String.(cells[:, 2]),
                 value = y, x = Float64.(cells[:, 4]))
        formula = name == "intercepts" ? @formula(value ~ 1) : @formula(value ~ 1 + x)
        fit = gllvm(formula, table; K = 0, response = :response, unit = :unit, keep_data = true)
        p = length(unique(table.response))
        Y = permutedims(reshape(y, :, p))
        X = modelmatrix(fit)
        measured = .!ismissing.(Y)
        μ = predict(fit, Y)
        @test fit.converged
        @test size(fit.pars.Λ) == (p, 0)
        @test size(getLV(fit, Y)) == (size(Y, 2), 0)
        @test dof(fit) == size(X, 2) + 1
        metrics, header = readdlm(joinpath(out, "$name-metrics.csv"), ',', Any; header = true)
        col(key) = only(findall(==(key), vec(header)))
        r_ll = Float64(metrics[1, col("loglik")])
        r_n = Int(metrics[1, col("nobs")])
        @test size(X, 1) == nobs(fit) == r_n
        @test coef(fit) ≈ Float64.(metrics[:, col("estimate")]) atol = 1e-4 rtol = 0
        @test fit.pars.σ_eps ≈ Float64(metrics[1, col("sigma")]) atol = 1e-8 rtol = 0
        @test loglikelihood(fit) ≈ r_ll atol = 1e-6 rtol = 0
        @test dof_residual(fit) == r_n - dof(fit)
        @test μ[measured] ≈ X * Float64.(metrics[:, col("estimate")]) atol = 1e-4 rtol = 0
        prediction = readdlm(joinpath(out, "$name-prediction.csv"), ',', Any; skipstart = 1)
        order = Dict((Int(unit), String(response)) => Float64(value)
                     for (unit, response, value) in eachrow(prediction))
        row_keys = [(unit, response) for response in sort(unique(table.response)), unit in sort(unique(table.unit))]
        expected = [order[key] for key in row_keys[measured]]
        @test maximum(abs, μ[measured] - expected) < 1e-4
        @test fitted(fit, Y)[measured] == μ[measured]
        wald = confint(fit, Y; method = :wald, parm = "beta")
        @test wald.pd_hessian
        @test wald.se ≈ Float64.(metrics[:, col("se")]) atol = 1e-4 rtol = 0
        @test standard_errors(fit).se[1:length(coef(fit))] ≈ wald.se
        @test summary(fit; report = true).se_status === :ok
        @test size(simulate(fit, size(Y, 2); rng = MersenneTwister(22))) == size(Y)
        changed = copy(Y)
        changed[findfirst(measured)] += 1
        @test_throws ArgumentError confint(fit, changed; method = :wald)
        @info "Ordinary rank-zero Gaussian parity" name likelihood_gap=abs(loglikelihood(fit)-r_ll) se_gap=maximum(abs,wald.se - Float64.(metrics[:,col("se")]))
    end
end

@testset "Wide rank-zero Gaussian and first-latent comparison" begin
    cells = readdlm(joinpath(out, "intercepts-data.csv"), ',', Any; skipstart = 1)
    Y = permutedims(reshape(Float64.(cells[:, 3]), :, 3))
    units = sort(unique(Int.(cells[:, 1])))
    data = (; unit = units, a = collect(Y[1, :]), b = collect(Y[2, :]), c = collect(Y[3, :]))
    zero = gllvm(:(responses(a, b, c) ~ 1), data; unit = :unit)
    one = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false)),
                data; unit = :unit)
    @test coef(zero) ≈ vec(mean(Y; dims = 2))
    @test predict(zero; re_form = :zero) == predict(zero)
    @test summary(zero).se_status === :ok
    @test anova(zero, one).test[2] == "refused"
    @test ismissing(anova(zero, one).pvalue[2])
    target = only(readdlm(joinpath(out, "anova-first-latent.csv"), ',', Float64; skipstart = 1))
    @test anova(zero, one).LRT[2] ≈ target atol = 1e-6 rtol = 0
    target = vec(readdlm(joinpath(out, "intercept-profile.csv"), ',', Float64; skipstart = 1))
    interval = confint(zero; parm = "b_fix[1]", method = :profile, format = :matrix)
    @test vec(Matrix(interval)) ≈ target atol = 5e-5 rtol = 0
    @test_throws ArgumentError select_lv(:(responses(a, b, c) ~ 1), data; unit = :unit, d_max = 1)
end

@testset "Rank-zero Gaussian fit guards and offset" begin
    Y = [1.0 3.0 2.0 4.0; 1.5 2.0 6.0 3.0]
    core = fit_gllvm(Y; K = 0)
    shifted = fit_gllvm(Y; K = 0, offset = 0.25)
    @test coef(shifted) .+ 0.25 ≈ coef(core)
    @test loglikelihood(shifted) ≈ loglikelihood(core)
    @test predict(shifted, Y) ≈ predict(core, Y)
    @test_throws ArgumentError fit_gllvm(fill(3.0, 2, 4); K = 0)
    @test_throws ArgumentError fit_gaussian_gllvm(Y; K = 0, X = ones(2, 4, 2))
    @test_throws ArgumentError fit_gaussian_gllvm(Y; K = 0, aghq = true)
    @test_throws ArgumentError fit_gaussian_gllvm(Y; K = 0, K_W = 1)
end
